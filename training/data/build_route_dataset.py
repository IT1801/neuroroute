"""Route dataset: one row per prompt with the best route (training/configs/route_dataset.yaml).

SPROUT rows (all 42,900 cleaned rows, existing train/calibration/eval splits kept):
  score per model  exact match where checkable (MATH, MMLU-Pro), else SPROUT's stored judge
  route            cheapest model (by mean cost: the model_routes order) whose score is
                   within `margin` of the best score on that prompt; if no model reaches
                   `sufficient_score`, `unsolved_route` (D-004) and `unsolved = True`
Synthetic rows (routes SPROUT cannot label): templated prompts from synthetic_routes.yaml,
  split by template so eval patterns are unseen in train.

Nothing is filtered here (noisy / unsolved rows are flagged, not dropped): which rows
training uses is a training-time decision, and the EDA should see everything.

Run:  python -m training.data.build_route_dataset
"""

from __future__ import annotations

import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict

from training.data.exact_match import CHECKERS
from training.data.prepare_sprout import parse_score
from training.settings import REPO_ROOT

CONFIG = REPO_ROOT / "training" / "configs" / "route_dataset.yaml"
_SLOT_RE = re.compile(r"\{(\w+)(?:\[(\d+)\])?\}")
_WS_RE = re.compile(r"\s+")
_BATCH_ROWS = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticCfg(_Strict):
    seed: int
    per_route: int
    max_draws_factor: int
    template_retire_after_dups: int
    max_per_template: int
    split_fractions: dict[str, float]
    exclude_example_files: list[Path]


class BalanceCfg(_Strict):
    target_per_route: int
    stratify_by: str
    seed: int


class RouteDatasetCfg(_Strict):
    sprout_dir: Path
    sprout_labels: Path
    models_config: Path
    synthetic_templates: Path
    out_parquet: Path
    out_csv: Path
    model_routes: dict[str, str]
    margin: float
    sufficient_score: float
    unsolved_route: str
    score_tolerance: float
    synthetic: SyntheticCfg
    balance: BalanceCfg


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _prices(models_yaml: Path) -> dict[str, tuple[float, float]]:
    """SPROUT column -> (USD per input token, USD per output token)."""
    raw = yaml.safe_load(models_yaml.read_text())
    out = {}
    for role in raw["roles"].values():
        col = role.get("sprout_column")
        if col:
            out[col] = (role["price_in_per_mtok"] / 1e6, role["price_out_per_mtok"] / 1e6)
    return out


# --------------------------------------------------------------------------- SPROUT part


def _score_models(cfg: RouteDatasetCfg, ids: set[str], source_of: dict[str, str]) -> pd.DataFrame:
    prices = _prices(REPO_ROOT / cfg.models_config)
    cols = list(cfg.model_routes.values())
    missing = [c for c in cols if c not in prices]
    if missing:
        raise ValueError(f"no price in models.yaml for SPROUT columns {missing}")
    rows: list[dict[str, object]] = []
    for f in sorted((REPO_ROOT / cfg.sprout_dir).glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(
            batch_size=_BATCH_ROWS, columns=["key", "golden_answer", *cols]
        ):
            b = batch.to_pydict()
            for i, key in enumerate(b["key"]):
                if key not in ids:
                    continue
                check = CHECKERS.get(source_of[key])
                row: dict[str, object] = {"id": key}
                for route, col in cfg.model_routes.items():
                    cell = b[col][i]
                    judge = parse_score(cell)
                    exact = None
                    if check is not None and cell and cell.get("response"):
                        exact = check(str(cell["response"]), str(b["golden_answer"][i] or ""))
                    if exact is not None:
                        score, src = float(exact), "exact"
                    elif judge is not None:
                        score, src = judge, "judge"
                    else:
                        score, src = math.nan, "missing"
                    p_in, p_out = prices[col]
                    tin = int((cell or {}).get("num_input_tokens") or 0)
                    tout = int((cell or {}).get("num_output_tokens") or 0)
                    row[f"score_{route}"] = score
                    row[f"score_src_{route}"] = src
                    row[f"judge_{route}"] = judge if judge is not None else math.nan
                    row[f"cost_{route}"] = tin * p_in + tout * p_out if cell else math.nan
                rows.append(row)
    return pd.DataFrame(rows)


def _label(row: pd.Series, cfg: RouteDatasetCfg) -> tuple[str | None, str, float, int, str | None]:
    """(route, reason, best_score, n_candidates within margin, route by per-answer cost)."""
    order = list(cfg.model_routes)
    scores = {r: row[f"score_{r}"] for r in order if not math.isnan(row[f"score_{r}"])}
    if not scores:
        return None, "no_scores", math.nan, 0, None
    best = max(scores.values())
    floor = best - cfg.margin - cfg.score_tolerance
    cands = [r for r in order if r in scores and scores[r] >= floor]  # cheapest first
    if best < cfg.sufficient_score:
        return cfg.unsolved_route, "unsolved", best, len(cands), cfg.unsolved_route

    def row_cost(r: str) -> tuple[float, int]:
        c = row[f"cost_{r}"]
        return (math.inf if math.isnan(c) else c, order.index(r))

    return cands[0], "cheapest_within_margin", best, len(cands), min(cands, key=row_cost)


def build_sprout(cfg: RouteDatasetCfg) -> pd.DataFrame:
    keep = ["id", "source", "split", "prompt", "router_text", "label", "unsolved", "label_noisy"]
    base = pd.read_parquet(REPO_ROOT / cfg.sprout_labels, columns=keep).rename(
        columns={"label": "old_label_3tier", "unsolved": "old_unsolved"}
    )
    scored = _score_models(cfg, set(base["id"]), dict(zip(base["id"], base["source"], strict=True)))
    df = base.merge(scored, on="id", how="left", validate="one_to_one")
    lab = df.apply(lambda r: _label(r, cfg), axis=1, result_type="expand")
    df["route"], df["route_reason"], df["best_score"] = lab[0], lab[1], lab[2]
    df["n_within_margin"], df["route_by_row_cost"] = lab[3], lab[4]
    df["unsolved"] = df["route_reason"] == "unsolved"
    df["origin"] = "sprout"
    df["template_id"] = pd.NA
    return df


# --------------------------------------------------------------------------- synthetic part


def _excluded_texts(cfg: RouteDatasetCfg) -> set[str]:
    out: set[str] = set()

    def walk(x: object) -> None:
        if isinstance(x, str):
            out.add(_norm(x))
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    for f in cfg.synthetic.exclude_example_files:
        raw = yaml.safe_load((REPO_ROOT / f).read_text())
        walk(raw.get("examples"))
        walk(raw.get("no_tool_examples"))
    return out


def _fill(
    template: str, spec: dict[str, object], rng: random.Random, overrides: dict[str, list[object]]
) -> str:
    slots: dict[str, list[object]] = {**spec["slots"], **overrides}  # type: ignore[dict-item]
    numbers: dict[str, dict[str, float]] = spec["numbers"]  # type: ignore[assignment]
    picked: dict[str, object] = {}  # indexed slots ({unit_pair[0]}/{unit_pair[1]}) share a pick

    def one(m: re.Match[str]) -> str:
        name, idx = m.group(1), m.group(2)
        if name in numbers:
            n = numbers[name]
            dec = int(n.get("decimals", 0))
            v = rng.uniform(n["min"], n["max"])
            return f"{v:.{dec}f}" if dec else str(round(v))
        if name not in slots:
            raise KeyError(f"synthetic template uses unknown slot {name!r}")
        if idx is None:
            # "{city}" and "{city2}" in one prompt never get the same value.
            partner = name[:-1] if name.endswith("2") else name + "2"
            options = [v for v in slots[name] if v != picked.get(partner)] or slots[name]
            picked[name] = rng.choice(options)
            return str(picked[name])
        if name not in picked:
            picked[name] = rng.choice(slots[name])
        return str(picked[name][int(idx)])  # type: ignore[index]

    return _SLOT_RE.sub(one, template)


def _template_splits(made: list[int], fractions: dict[str, float]) -> list[str]:
    """Whole templates to splits, balancing PROMPT counts (not template counts): biggest
    template first, each to the split furthest below its target share of prompts."""
    total = sum(made)
    have = dict.fromkeys(fractions, 0)
    split = [""] * len(made)
    for t in sorted(range(len(made)), key=lambda i: -made[i]):
        s = max(fractions, key=lambda k: fractions[k] * total - have[k])
        split[t] = s
        have[s] += made[t]
    return split


def build_synthetic(cfg: RouteDatasetCfg) -> pd.DataFrame:
    spec = yaml.safe_load((REPO_ROOT / cfg.synthetic_templates).read_text())
    excluded = _excluded_texts(cfg)
    rng = random.Random(cfg.synthetic.seed)  # noqa: S311 - reproducible sampling, not crypto
    rows: list[dict[str, object]] = []
    for route, rspec in spec["routes"].items():
        raw_templates: list[str | dict[str, object]] = rspec["templates"]
        templates = [x if isinstance(x, str) else str(x["text"]) for x in raw_templates]
        overrides = [
            {} if isinstance(x, str) else dict(x.get("slots") or {}) for x in raw_templates
        ]
        seen: set[str] = set()
        dropped = 0
        made = [0] * len(templates)  # unique prompts per template
        retire = cfg.synthetic.template_retire_after_dups
        dups = [0] * len(templates)  # consecutive duplicate draws per template
        for _ in range(cfg.synthetic.per_route * cfg.synthetic.max_draws_factor):
            cap = cfg.synthetic.max_per_template
            live = [i for i in range(len(templates)) if dups[i] < retire and made[i] < cap]
            if len(seen) >= cfg.synthetic.per_route or not live:
                break
            t = min(live, key=lambda i: (made[i], rng.random()))  # round-robin, random ties
            text = _fill(templates[t], spec, rng, overrides[t])
            key = _norm(text)
            if key in seen:
                dups[t] += 1
                continue
            dups[t] = 0
            if key in excluded:
                dropped += 1
                continue
            seen.add(key)
            made[t] += 1
            rows.append(
                {
                    "id": f"syn-{route}-{len(seen):04d}",
                    "source": f"synthetic/{route}",
                    "split": "",  # set below, once every template's prompt count is known
                    "prompt": text,
                    "router_text": text,
                    "route": route,
                    "route_reason": rspec["reason"],
                    "origin": "synthetic",
                    "template_id": f"{route}#{t:02d}",
                    "unsolved": False,
                    "label_noisy": False,
                }
            )
        splits = _template_splits(made, cfg.synthetic.split_fractions)
        for r in rows:
            if r["route"] == route:
                r["split"] = splits[int(str(r["template_id"]).split("#")[1])]
        short = sum(1 for m in made if m < cfg.synthetic.max_per_template)
        print(
            f"  synthetic {route:18} {len(seen):4d} prompts from {len(templates)} templates"
            f" ({dropped} draws dropped as detector examples; {short} templates below the cap)"
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- balance


def mark_balanced_train(df: pd.DataFrame, cfg: BalanceCfg) -> pd.Series:
    """True for the train rows kept in the balanced subset (see route_dataset.yaml `balance`)."""
    keep = pd.Series(False, index=df.index)
    train = df[df["split"] == "train"]
    for _, g in train.groupby("route"):
        if len(g) <= cfg.target_per_route:
            keep[g.index] = True
            continue
        frac = cfg.target_per_route / len(g)
        picked = g.groupby(cfg.stratify_by, group_keys=False).sample(
            frac=frac, random_state=cfg.seed
        )
        keep[picked.index] = True
    return keep


# --------------------------------------------------------------------------- main


def main() -> None:
    cfg = RouteDatasetCfg.model_validate(yaml.safe_load(CONFIG.read_text()))
    print("scoring SPROUT rows ...")
    sprout = build_sprout(cfg)
    no_scores = int(sprout["route"].isna().sum())
    if no_scores:
        print(f"  dropped {no_scores} SPROUT rows with no model scores at all")
        sprout = sprout[sprout["route"].notna()]
    print("generating synthetic rows ...")
    syn = build_synthetic(cfg)
    df = pd.concat([sprout, syn], ignore_index=True)
    first = ["prompt", "route", "route_reason", "origin", "source", "split"]
    df = df[first + [c for c in df.columns if c not in first]]
    df["prompt_chars"] = df["prompt"].str.len()
    df["train_balanced"] = mark_balanced_train(df, cfg.balance)
    (REPO_ROOT / cfg.out_parquet).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(REPO_ROOT / cfg.out_parquet, index=False)
    df.to_csv(REPO_ROOT / cfg.out_csv, index=False)
    print(f"wrote {len(df)} rows -> {cfg.out_parquet} and {cfg.out_csv}")
    np.set_printoptions(linewidth=140)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
