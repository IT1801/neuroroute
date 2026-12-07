"""Post-generation confidence (stage 6, docs/04): P(this tier's answer suffices).

The router decides before any model has answered, and the ceiling study
(training/experiments/ceiling.py) shows that a prompt-only router tops out well below the labels'
predictable ceiling. The rest of the signal appears once an answer exists. Per tier in
`postgen.heads`, this predicts the same label as the router head (the tier model's
answer scores >= `sufficient_score`) from:

  router inputs     the v6 router's prompt features (embedding, hand, kNN)
  answer features   length, hedging, refusal, final-answer marker, self-correction,
                    repetition, clean ending, digits/LaTeX, options named
  answer embedding  bge-small over the answer's last `tail_chars` characters
  cosine            prompt routing embedding vs answer embedding

Answers are SPROUT's own generations of our tier models (D-013). SPROUT has no token
logprobs, so docs/04 signal 2 is not here yet.

Variants (`postgen.variants`): router (prompt only), response (answer only), postgen
(both). Chosen on `postgen.select_on`; eval only reports, with a paired bootstrap vs
the router variant.

Then the cascade this enables: always try T1; keep its answer if P(T1 ok) >= a, else ask
T2 and keep it if P(T2 ok) >= b, else T3. Paid cost includes every attempt. Knobs on
selection, scored on eval, against the router's two-step routing on the same rows.

Run:  python -m training.experiments.postgen
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from training.experiments.knn_router import paired_delta
from training.features.embed import encode
from training.models.train_lgbm import fit_head, load_router_data
from training.models.train_tier import (
    HELDOUT,
    SPLITS,
    baselines,
    classification_report,
    fmt_target,
    select_targets,
    tier_cost,
    two_step_report,
)
from training.settings import ModelsConfig, PostgenCfg, TrainConfig, load_config, load_models

RESPONSE_FEATURES = [
    "log_out_tokens",
    "log_chars",
    "len_ratio_to_prompt",
    "n_hedges",
    "n_refusals",
    "has_final_marker",
    "n_self_corrections",
    "ends_clean",
    "repeat_4gram_frac",
    "digit_frac",
    "log_latex_marks",
    "n_options_named",
    "n_lines_log",
    "has_code_block",
    "n_question_marks",
]
_OPTION_NAMED_RE = re.compile(r"\(([A-J])\)|answer is:?\s*\(?([A-J])\b", re.I)
_CLEAN_END = tuple(".!?)]}$`\"'*")


def load_answers(cfg: TrainConfig, models: ModelsConfig, tiers: list[str]) -> pd.DataFrame:
    """SPROUT answer text + output tokens for each tier model, keyed by prompt id."""
    cols = {t: models.tier_role(t).sprout_column for t in tiers}
    parts = []
    for f in sorted(cfg.path(cfg.data.cache_dir).glob("*.parquet")):
        fields = ["key"]
        for c in cols.values():
            fields += [f"{c}.response", f"{c}.num_output_tokens"]
        tb = pq.read_table(f, columns=fields).to_pandas()
        names = ["id"]
        for t in cols:
            names += [f"answer_{t}", f"ans_tok_{t}"]
        tb.columns = names
        parts.append(tb)
    return pd.concat(parts, ignore_index=True).drop_duplicates("id").set_index("id")


def _count(t: str, words: list[str]) -> float:
    return float(sum(t.count(w) for w in words))


def response_features(
    answers: pd.Series, tokens: pd.Series, prompts: pd.Series, pc: PostgenCfg
) -> np.ndarray:
    rows = []
    for a, tok, p in zip(answers.fillna(""), tokens.fillna(0), prompts, strict=True):
        low = a.lower()
        words = low.split()
        grams = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
        named = {x for m in _OPTION_NAMED_RE.findall(a) for x in m if x}
        n = max(len(a), 1)
        rows.append(
            [
                float(np.log1p(tok)),
                float(np.log1p(len(a))),
                float(np.log1p(len(a)) - np.log1p(len(p))),
                _count(low, pc.hedges),
                _count(low, pc.refusals),
                float(any(m in low for m in pc.final_markers)),
                _count(low, pc.self_corrections),
                float(a.rstrip().endswith(_CLEAN_END)),
                1.0 - len(set(grams)) / len(grams) if grams else 0.0,
                sum(c.isdigit() for c in a) / n,
                float(np.log1p(a.count("$") + a.count("\\"))),
                float(len({x.upper() for x in named})),
                float(np.log1p(a.count("\n"))),
                float("```" in a),
                float(a.count("?")),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def answer_embeddings(cfg: TrainConfig, ids: pd.Series, tails: pd.Series, tier: str) -> np.ndarray:
    """bge-small over answer tails, cached by encoder + length + tail size + content."""
    pc = cfg.postgen
    h = hashlib.sha256(
        f"{cfg.encoder.name}|{pc.embed_max_seq_length}|{pc.tail_chars}|{tier}".encode()
    )
    h.update(
        "".join(ids + tails.map(lambda t: hashlib.sha256(t.encode()).hexdigest()[:16])).encode()
    )
    path = cfg.path(cfg.encoder.embeddings_dir) / "postgen" / f"{tier}_{h.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    cfg_r = cfg.model_copy(
        update={
            "encoder": cfg.encoder.model_copy(update={"max_seq_length": pc.embed_max_seq_length})
        }
    )
    emb = encode(cfg_r, tails.tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def cascade_points(
    p1: dict[str, np.ndarray],
    p2: dict[str, np.ndarray],
    frames: dict[str, pd.DataFrame],
    models: ModelsConfig,
    cfg: TrainConfig,
    router_p1: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Post-generation cascade; every attempt is paid.

    Try T1 only if the router's P(T1 ok) >= r (r = 0: always try, the plain cascade).
    Keep T1's answer if P(T1 answer ok) >= a, else ask T2 and keep it if
    P(T2 answer ok) >= b, else T3. `t1_wasted_share` is the share that paid for a T1
    answer and then escalated anyway: those requests also wait for it.
    """
    tiers = cfg.labels.tiers
    grid = cfg.routing_eval.two_step_grid
    r_grid = [0.0] if router_p1 is None else [0.0, *grid]
    pre = {}
    for s in HELDOUT:
        df = frames[s]
        pre[s] = (
            np.stack([df[f"score_{t}"].fillna(0.0).to_numpy() for t in tiers], axis=1),
            np.stack([tier_cost(df, models, t) for t in tiers], axis=1),
        )
    points = []
    for r in r_grid:
        for a in grid:
            for b in grid:
                pt: dict[str, Any] = {"knob": {"r": r, "a": a, "b": b}}
                for s in HELDOUT:
                    scores, costs = pre[s]
                    tried = np.ones(len(p1[s]), bool) if router_p1 is None else router_p1[s] >= r
                    choice = np.where(tried & (p1[s] >= a), 0, np.where(p2[s] >= b, 1, 2))
                    paid = (
                        tried * costs[:, 0]
                        + (choice >= 1) * costs[:, 1]
                        + (choice == 2) * costs[:, 2]
                    )
                    got = scores[np.arange(len(choice)), choice]
                    pt[s] = {
                        "mean_score": round(float(got.mean()), 4),
                        "success_rate": round(
                            float((got >= cfg.labels.sufficient_score).mean()), 4
                        ),
                        "cost_per_1k_usd": round(float(paid.mean() * 1000), 4),
                        "t1_tried_share": round(float(tried.mean()), 4),
                        "t1_wasted_share": round(float((tried & (choice >= 1)).mean()), 4),
                        **{
                            f"share_{t}": round(float((choice == i).mean()), 4)
                            for i, t in enumerate(tiers)
                        },
                    }
                points.append(pt)
    return points


def policy_targets(
    points: list[dict[str, Any]], base_top: dict[str, Any], cfg: TrainConfig
) -> dict[str, Any]:
    """select_targets, plus how many requests tried T1 and how many wasted that try."""
    targets = select_targets(points, base_top, cfg)
    for v in targets.values():
        if v is not None:
            match = next(p for p in points if p["knob"] == v["knob"])
            v["t1_tried_share"] = match["eval"]["t1_tried_share"]
            v["t1_wasted_share"] = match["eval"]["t1_wasted_share"]
    return targets


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    pc = cfg.postgen
    t_start = time.perf_counter()

    # Encode answers before any LightGBM fit: torch after LightGBM can hang on macOS
    # (two libomp copies; see train_lgbm.latency).
    rd = load_router_data(cfg)
    df, masks = rd.split.df, rd.split.masks
    tiers = list(pc.heads)
    ans = load_answers(cfg, models, tiers).reindex(df["id"])
    resp_emb, resp_feat, cos = {}, {}, {}
    for t in tiers:
        text = ans[f"answer_{t}"].fillna("").astype(str)
        tails = text.str[-pc.tail_chars :].where(text.str.len() > 0, "(empty)")
        e = answer_embeddings(cfg, df["id"].reset_index(drop=True), tails.reset_index(drop=True), t)
        f = response_features(text, ans[f"ans_tok_{t}"], df["router_text"], pc)
        resp_emb[t] = {s: e[m] for s, m in masks.items()}
        resp_feat[t] = {s: f[m] for s, m in masks.items()}
        cos[t] = {}
        for s in SPLITS:
            pe = rd.emb[s] / np.linalg.norm(rd.emb[s], axis=1, keepdims=True).clip(min=1e-12)
            cos[t][s] = np.sum(pe * resp_emb[t][s], axis=1, keepdims=True).astype(np.float32)
    print("answer features ready", flush=True)

    knn = rd.knn or {s: np.zeros((len(rd.emb[s]), 0), np.float32) for s in SPLITS}
    bins = cfg.calibration.ece_bins
    report: dict[str, Any] = {
        "rows_used": rd.split.sizes,
        "response_features": RESPONSE_FEATURES,
        "heads": {},
    }
    probs: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for tier, head in pc.heads.items():
        y = rd.labels(cfg, head)
        inputs = {
            "router": (rd.emb, {s: np.hstack([rd.hand[s], knn[s]]) for s in SPLITS}),
            "response": (
                resp_emb[tier],
                {s: np.hstack([resp_feat[tier][s], cos[tier][s]]) for s in SPLITS},
            ),
            "postgen": (
                {s: np.hstack([rd.emb[s], resp_emb[tier][s]]) for s in SPLITS},
                {
                    s: np.hstack([rd.hand[s], knn[s], resp_feat[tier][s], cos[tier][s]])
                    for s in SPLITS
                },
            ),
        }
        unknown = set(pc.variants) - set(inputs)
        if unknown or "router" not in pc.variants:
            raise ValueError(f"postgen.variants must include router and only {sorted(inputs)}")
        hr: dict[str, Any] = {"tier": tier, "variants": {}}
        probs[head] = {}
        for v in pc.variants:
            e, h = inputs[v]
            t0 = time.perf_counter()
            st = fit_head(cfg, e, h, y, head)
            probs[head][v] = {s: st["probs"][s][:, 1] for s in HELDOUT}
            r: dict[str, Any] = {"train_seconds": round(time.perf_counter() - t0, 1)}
            for s in HELDOUT:
                c = classification_report(st["probs"][s], y[s], ["no", "yes"], bins)
                r[s] = {"auc": c["auc"], "ece": c["ece"]}
            if v != "router":
                r["vs_router"] = {
                    s: paired_delta(
                        y[s],
                        probs[head]["router"][s],
                        probs[head][v][s],
                        pc.bootstrap_resamples,
                        cfg.seed,
                    )
                    for s in HELDOUT
                }
            hr["variants"][v] = r
            print(
                f"  {tier} {head:<16} {v:<9} sel AUC {r['selection']['auc']:.4f}  "
                f"eval AUC {r['eval']['auc']:.4f}  ECE {r['eval']['ece']:.4f}",
                flush=True,
            )
        sel = {v: hr["variants"][v][pc.select_on]["auc"] for v in pc.variants}
        hr["winner"] = max(sel, key=sel.__getitem__)
        report["heads"][head] = hr

    # Cascade with each head's selected post-generation model vs the router's two-step.
    report["baselines"] = baselines(rd.split.frames, models, cfg)
    top = f"always_{cfg.labels.tiers[-1]}"
    base_top = {s: report["baselines"][s][top] for s in HELDOUT}
    w1 = report["heads"]["small_suffices"]["winner"]
    w2 = report["heads"]["medium_suffices"]["winner"]
    p1, p2 = probs["small_suffices"][w1], probs["medium_suffices"][w2]
    frames = rd.split.frames
    report["cascade"] = {
        "models": {"T1": w1, "T2": w2},
        "targets": policy_targets(cascade_points(p1, p2, frames, models, cfg), base_top, cfg),
    }
    report["hybrid"] = {
        "models": {"T1": w1, "T2": w2, "router": "router"},
        "targets": policy_targets(
            cascade_points(p1, p2, frames, models, cfg, probs["small_suffices"]["router"]),
            base_top,
            cfg,
        ),
    }

    def two_col(head: str) -> dict[str, np.ndarray]:
        p = probs[head]["router"]
        return {s: np.column_stack([1 - p[s], p[s]]) for s in HELDOUT}

    report["router_two_step"] = two_step_report(
        two_col("small_suffices"),
        two_col("medium_suffices"),
        rd.split.frames,
        models,
        cfg,
        base_top,
    )["targets"]

    run_id = f"{pc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s\n")
    for head, hr in report["heads"].items():
        print(f"{head} (scores the {hr['tier']} answer) — winner on {pc.select_on}: {hr['winner']}")
        for v, r in hr["variants"].items():
            d = r.get("vs_router", {}).get("eval")
            ds = f"  Δ vs router {d['delta']:+.4f} {d['ci95']}" if d else ""
            print(f"  {v:<9} eval AUC {r['eval']['auc']:.4f}  ECE {r['eval']['ece']:.4f}{ds}")
    print("\nknobs on SELECTION, scored on EVAL (cost includes every attempt):")
    print("  router two-step (pre-generation)")
    for q, v in report["router_two_step"].items():
        print(f"      {q:>4}: {fmt_target(v)}")
    for name, label in (
        ("cascade", f"cascade: always T1, post-generation checks ({w1} / {w2})"),
        ("hybrid", "hybrid: router decides whether to try T1, then post-generation checks"),
    ):
        print(f"  {label}")
        for q, v in report[name]["targets"].items():
            extra = (
                f"  T1 tried {v['t1_tried_share']:.1%}, wasted {v['t1_wasted_share']:.1%}"
                if v
                else ""
            )
            print(f"      {q:>4}: {fmt_target(v)}{extra}")


if __name__ == "__main__":
    main()
