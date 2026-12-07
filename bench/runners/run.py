"""Benchmark harness entry point (docs/08): NeuroRoute vs the four baselines.

Policies (user decision): B0 always-T3, B1 always-T1, B2 cost-matched random router,
NeuroRoute without escalation, and full NeuroRoute. B2 needs NeuroRoute's tier mix, and
both NeuroRoute policies need `pipeline.factory`; policies that cannot run are listed as
skipped in the report, never silently dropped.

Run:
  python -m bench.runners.run --mode replay --data-root ../neuroroute          # free
  python -m bench.runners.run --mode live --dry-run                            # cost estimate only
  python -m bench.runners.run --mode live --limit 5                            # paid pilot
  python -m bench.runners.run --mode live                                      # full, cap-checked
Output: runs/bench-<name>-<timestamp>/{report.json, report.md, scores.jsonl,
        sample.jsonl, meta.json, charts/}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from bench.baselines.always import run_always
from bench.baselines.random_router import run_random
from bench.core.contracts import BenchItem, ItemOutcome
from bench.core.env import RunEnv
from bench.core.settings import DEFAULT_CONFIG, REPO_ROOT, BenchConfig, Mode, ModelsConfig
from bench.reporting.metrics import summarize
from bench.reporting.report import REFERENCE_POLICY, BenchReport, SampleInfo, SpendInfo, render
from bench.runners.judge import Judge
from bench.runners.live import LiveClient, ResponseCache, api_key
from bench.runners.pipeline import PipelineFactory, load_factory, run_pipeline

ALL_POLICIES = ["B0_always_T3", "B1_always_T1", "neuroroute", "neuroroute_no_escalation",
                "B2_random"]  # fmt: skip
PIPELINE_POLICIES = {
    "neuroroute": True,
    "neuroroute_no_escalation": False,
    "neuroroute_v2": True,
}  # -> escalation; fmt: skip
# D-036 / D-037: V2 (Jev routes and verifies), live only; opt in with --systems.
PIPELINE_VERSION = {"neuroroute_v2": "v2"}


# ---------------------------------------------------------------- cost estimate (live)


def estimate_live_usd(
    cfg: BenchConfig, models: ModelsConfig, items: list[BenchItem], policies: list[str]
) -> dict[str, float]:
    """Upper-bound spend from SPROUT's token counts for these prompts.

    Direct answers already in the response cache are free and excluded. Each pipeline
    policy is costed as every tier plus the verifier once per prompt (escalation all the
    way up). Every answer is assumed to need one judge call.
    """
    if any(not it.stored for it in items):
        return _estimate_without_stored(cfg, models, items, policies)
    cache = ResponseCache(cfg.repo_path(cfg.live.cache_dir) / "responses.jsonl")
    cap = cfg.live.answer_max_tokens  # live answers stop here
    tiers_needed: set[str] = set()
    if "B0_always_T3" in policies:
        tiers_needed.add(cfg.tiers[-1])
    if "B1_always_T1" in policies:
        tiers_needed.add(cfg.tiers[0])
    if "B2_random" in policies:
        tiers_needed.update(cfg.tiers)
    answers, n_answers = 0.0, 0
    for it in items:
        for t in sorted(tiers_needed):
            role = models.tier_role(t)
            body = {
                "model": role.model,
                "messages": [{"role": "user", "content": it.prompt}],
                "max_tokens": cfg.live.answer_max_tokens,
                "temperature": 0,
                "usage": {"include": True},
            }
            if ResponseCache.key(body) in cache.items:
                continue
            a = it.stored[t]
            answers += models.usd(models.tiers[t], a.tokens_in, min(a.tokens_out, cap))
            n_answers += 1
    pipeline = 0.0
    n_pipe = sum(p in PIPELINE_POLICIES for p in policies)
    for it in items:
        for key, a in it.stored.items():
            role = key if key == "verifier" else models.tiers[key]
            pipeline += n_pipe * models.usd(role, a.tokens_in, min(a.tokens_out, cap))
    n_answers += n_pipe * len(items)
    j = cfg.judge
    template = len(cfg.repo_path(j.prompt_path).read_text())
    mean_chars = sum(
        template + len(it.prompt) + len(it.golden_answer or "")
        + cfg.live.chars_per_token_est * max(min(a.tokens_out, cap) for a in it.stored.values())
        for it in items
    ) / max(len(items), 1)  # fmt: skip
    judge = (
        n_answers
        * (
            mean_chars / cfg.live.chars_per_token_est * j.price_in_per_mtok
            + j.out_tokens_est * j.price_out_per_mtok
        )
        / 1e6
    )
    return {"answers": answers, "pipeline": pipeline, "judge": judge,
            "total": answers + pipeline + judge}  # fmt: skip


DIRECT_TIER = {"B0_always_T3": -1, "B1_always_T1": 0}  # index into cfg.tiers


def _estimate_without_stored(
    cfg: BenchConfig, models: ModelsConfig, items: list[BenchItem], policies: list[str]
) -> dict[str, float]:
    """Public eval set (D-037): no token counts, so per-prompt spend measured on the D-032
    run (bench.yaml live.per_prompt_usd_est). Direct answers already cached are free."""
    est = cfg.live.per_prompt_usd_est
    missing = [p for p in policies if p not in est]
    if missing:
        raise SystemExit(f"bench.yaml live.per_prompt_usd_est has no estimate for {missing}")
    n = len(items)
    cache = ResponseCache(cfg.repo_path(cfg.live.cache_dir) / "responses.jsonl")
    answers = 0.0
    for p in policies:
        if p in PIPELINE_POLICIES:
            continue
        model = models.tier_role(cfg.tiers[DIRECT_TIER[p]]).model if p in DIRECT_TIER else None
        for it in items:
            body = {
                "model": model,
                "messages": [{"role": "user", "content": it.prompt}],
                "max_tokens": cfg.live.answer_max_tokens,
                "temperature": 0,
                "usage": {"include": True},
            }
            if model is None or ResponseCache.key(body) not in cache.items:
                answers += est[p]
    pipeline = sum(est[p] for p in policies if p in PIPELINE_POLICIES) * n
    judged = sum(it.grading == "judge" for it in items) * len(policies)
    judge = judged * est.get("judge", 0.0)
    return {"answers": answers, "pipeline": pipeline, "judge": judge,
            "total": answers + pipeline + judge}  # fmt: skip


def load_item_file(path: Path) -> list[BenchItem]:
    """A frozen item file (D-037), e.g. bench/datasets/public/public_eval_300.jsonl."""
    return [BenchItem.model_validate_json(ln) for ln in path.read_text().splitlines() if ln]


# ---------------------------------------------------------------- run


async def run_policies(
    items: list[BenchItem],
    policies: list[str],
    env: RunEnv,
    factory: PipelineFactory | None,
    spans_dir: Path | None = None,
) -> tuple[dict[str, list[ItemOutcome]], dict[str, str]]:
    """`spans_dir`: the run directory; the pipeline writes its spans/traces there
    (`<run_dir>/spans.jsonl`), never to the live UI file (user decision 2026-12-05)."""
    out: dict[str, list[ItemOutcome]] = {}
    skipped: dict[str, str] = {}
    tiers = env.cfg.tiers
    for p in policies:
        if p == "B0_always_T3":
            out[p] = await run_always(items, tiers[-1], p, env)
        elif p == "B1_always_T1":
            out[p] = await run_always(items, tiers[0], p, env)
        elif p in PIPELINE_POLICIES:
            if factory is None:
                skipped[p] = "pipeline.factory not set (orchestrator not wired yet)"
                continue
            flag = PIPELINE_POLICIES[p]
            kw = {"version": PIPELINE_VERSION[p]} if p in PIPELINE_VERSION else {}
            binding = (
                factory(env.mode, flag, spans_dir, **kw)
                if spans_dir is not None
                else factory(env.mode, flag, **kw)
            )
            out[p] = await run_pipeline(items, binding, p, env)
        elif p == "B2_random":
            if "neuroroute" not in out:
                skipped[p] = "needs NeuroRoute's tier mix; NeuroRoute did not run"
                continue
            out[p] = await run_random(items, out["neuroroute"], p, env)
        else:
            raise SystemExit(
                f"unknown policy {p!r}; choose from {[*ALL_POLICIES, *PIPELINE_VERSION]}"
            )
    return out, skipped


def git_sha() -> str | None:
    try:
        r = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip()


def notes_for(
    cfg: BenchConfig, mode: Mode, skipped: dict[str, str], outcomes: dict[str, list[ItemOutcome]]
) -> list[str]:
    notes = []
    if mode is Mode.REPLAY:
        notes.append(
            "REPLAY numbers are not live measurements: answers and quality scores are "
            "SPROUT's (its own judge), and every latency is an ESTIMATE."
        )
        if any(p in outcomes for p in PIPELINE_POLICIES):
            notes.append(
                "NeuroRoute in REPLAY: the verifier is a STAND-IN that passes an answer iff "
                "its stored SPROUT judge score is high enough (thresholds.yaml "
                "replay_verifier), i.e. the same label the score column uses. Escalation "
                "and abstention decisions therefore see the grade: an upper bound on what a "
                "real verifier achieves, not a result."
            )
        capped = {p: sum(o.tokens_capped for o in rows) for p, rows in outcomes.items()}
        if any(capped.values()):
            notes.append(
                f"Stored answers capped at {cfg.live.answer_max_tokens} output tokens for cost "
                "and estimated latency (SPROUT has runaway generations; LIVE stops there too): "
                + ", ".join(f"{p} {n}/{len(outcomes[p])}" for p, n in capped.items() if n)
                + "."
            )
        mism = {p: sum(o.text_mismatch for o in rows) for p, rows in outcomes.items()}
        if any(mism.values()):
            notes.append(
                "Response text differs from the stored answer scored for it (check the "
                "REPLAY client): " + ", ".join(f"{p} {n}" for p, n in mism.items() if n) + "."
            )
    for p, why in skipped.items():
        notes.append(f"{p} not run: {why}.")
    for p, rows in outcomes.items():
        errs = [o.error for o in rows if o.error]
        if errs:
            notes.append(f"{p}: {len(errs)} unscored item(s), e.g. {errs[0]!r}.")
    return notes


def new_run_dir(cfg: BenchConfig, name: str) -> tuple[str, Path, datetime]:
    ts = datetime.now(UTC)
    run_id = f"bench-{name}-{ts.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.repo_path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir, ts


def write_run(
    cfg: BenchConfig,
    models: ModelsConfig,
    mode: Mode,
    items: list[BenchItem],
    outcomes: dict[str, list[ItemOutcome]],
    skipped: dict[str, str],
    spend: SpendInfo,
    name: str,
    run: tuple[str, Path, datetime] | None = None,
    items_file: Path | None = None,
) -> Path:
    """`run`: (run_id, run_dir, ts) from `new_run_dir`, when the directory was made before
    the policies ran (the pipeline writes its spans into it)."""
    run_id, run_dir, ts = run or new_run_dir(cfg, name)
    ref = outcomes.get(REFERENCE_POLICY)
    summaries = {
        p: summarize(rows, cfg, None if p == REFERENCE_POLICY else ref)
        for p, rows in outcomes.items()
    }
    per_source: dict[str, int] = {}
    for it in items:
        per_source[it.source] = per_source.get(it.source, 0) + 1
    report = BenchReport(
        run_id=run_id,
        mode=mode.value,
        created_at=ts.isoformat(),
        git_sha=git_sha(),
        sample=SampleInfo(
            n=len(items),
            method=cfg.sample.method,
            seed=cfg.sample.seed,
            min_per_source=cfg.sample.min_per_source,
            per_source=per_source,
            split=cfg.data.split,
            near_dups_excluded=cfg.data.exclude_near_dups,
            items_file=str(items_file) if items_file else None,
        ),  # fmt: skip
        tier_models={t: models.tier_role(t).model for t in cfg.tiers},
        judge=cfg.judge.model if mode is Mode.LIVE else "SPROUT stored judge scores",
        pass_threshold=cfg.quality.pass_threshold,
        replay_tokens_cap=cfg.live.answer_max_tokens if mode is Mode.REPLAY else None,
        policies=summaries,
        skipped=skipped,
        notes=notes_for(cfg, mode, skipped, outcomes),
        spend=spend,
    )
    (run_dir / "report.json").write_text(report.model_dump_json(indent=2))
    (run_dir / "report.md").write_text(render(report))
    with (run_dir / "scores.jsonl").open("w") as f:
        for rows in outcomes.values():
            for o in rows:
                f.write(o.model_dump_json() + "\n")
    with (run_dir / "sample.jsonl").open("w") as f:
        for it in items:
            row = {"id": it.id, "source": it.source, "prompt": it.prompt,
                   "golden_answer": it.golden_answer, "grading": it.grading}  # fmt: skip
            f.write(json.dumps(row) + "\n")
    meta = {
        "run_id": run_id,
        "mode": mode.value,
        "git_sha": report.git_sha,
        "bench_config": json.loads(cfg.model_dump_json()),
        "models_config": yaml.safe_load(cfg.repo_path(cfg.models_config).read_text()),
        "seeds": {
            "sample": cfg.sample.seed,
            "bootstrap": cfg.stats.bootstrap_seed,
            "random_router": cfg.random_router.seed,
        },
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return run_dir


async def amain(args: argparse.Namespace) -> None:
    from bench.core.dataset import load_items  # pandas/pyarrow only when actually running
    from bench.core.settings import load_config, load_models

    cfg = load_config(args.config, args.data_root)
    if args.max_usd is not None:
        cfg = cfg.model_copy(update={"live": cfg.live.model_copy(update={"max_usd": args.max_usd})})
    models = load_models(cfg)
    mode = Mode(args.mode)
    policies = ALL_POLICIES if args.systems == "all" else args.systems.split(",")
    items = load_item_file(args.items) if args.items else load_items(cfg, models)
    if args.items and mode is Mode.REPLAY:
        raise SystemExit("--items (public eval set) has no stored answers: use --mode live")
    if args.exclude:
        # Prompts used for tuning (D-032): a JSON list of item ids, or {"exclude": [...]}.
        raw = json.loads(args.exclude.read_text())
        drop = set(raw["exclude"] if isinstance(raw, dict) else raw)
        n_before = len(items)
        items = [it for it in items if it.id not in drop]
        print(f"excluded {n_before - len(items)} of {n_before} sampled prompts ({args.exclude})")
    if args.offset:
        items = items[args.offset :]  # held-out slice of the same seeded sample (D-026)
    if args.limit:
        items = items[: args.limit]
    print(f"mode {mode.value}: {len(items)} prompts, policies {policies}")

    factory_spec = args.pipeline or cfg.pipeline.factory
    factory = load_factory(factory_spec) if factory_spec else None
    run = None

    if mode is Mode.REPLAY:
        env = RunEnv(cfg, models, mode)
        run = new_run_dir(cfg, args.name or cfg.run_name)
        outcomes, skipped = await run_policies(items, policies, env, factory, run[1])
        spend = SpendInfo()
    else:
        if missing := [it.id for it in items if not it.golden_answer]:
            raise SystemExit(f"{len(missing)} prompts have no reference answer, e.g. {missing[0]}")
        est = estimate_live_usd(cfg, models, items, policies)
        print(
            "estimated spend (upper bound): " + ", ".join(f"{k} ${v:.2f}" for k, v in est.items())
        )
        if est["total"] > cfg.live.max_usd:
            raise SystemExit(
                f"refusing to start: estimated ${est['total']:.2f} > live.max_usd "
                f"${cfg.live.max_usd:.2f}. Lower --limit or raise the cap in bench.yaml."
            )
        if args.dry_run:
            return
        async with httpx.AsyncClient() as http:
            client = LiveClient(cfg, http, api_key(cfg.live.api_key_env))
            judge = Judge(cfg, client)
            env = RunEnv(cfg, models, mode, client, judge)
            run = new_run_dir(cfg, args.name or cfg.run_name)
            # --chunk (D-037): every policy runs on each chunk before the next starts, and
            # a chunk starts only if its estimate fits under the cap, so a stopped run
            # stays paired (all policies on the same prompts).
            size = args.chunk or len(items)
            outcomes, skipped = {}, {}
            done: list[BenchItem] = []
            for k in range(0, len(items), size):
                part = items[k : k + size]
                need = estimate_live_usd(cfg, models, part, policies)["total"]
                if client.spent_usd + need > cfg.live.max_usd:
                    print(
                        f"stopping before prompt {k + 1}: spent ${client.spent_usd:.3f} + "
                        f"next chunk ~${need:.3f} > cap ${cfg.live.max_usd:.2f}"
                    )
                    break
                o, sk = await run_policies(part, policies, env, factory, run[1])
                for p, rows in o.items():
                    outcomes.setdefault(p, []).extend(rows)
                skipped.update(sk)
                done += part
                print(f"  {len(done)} prompts done, spent ${client.spent_usd:.3f}")
            items = done
        pipe = sum(o.usd for p in PIPELINE_POLICIES for o in outcomes.get(p, []))
        spend = SpendInfo(
            answers_usd=round(client.spent_usd - judge.spent_usd - pipe, 4),
            judge_usd=round(judge.spent_usd, 4),
            pipeline_usd=round(pipe, 4),
        )

    run_dir = write_run(
        cfg,
        models,
        mode,
        items,
        outcomes,
        skipped,
        spend,
        args.name or cfg.run_name,
        run,
        args.items,
    )
    print(f"run dir: {run_dir}")
    print((run_dir / "report.md").read_text())
    if not args.no_charts:
        from bench.reporting.charts import render_all

        for p in render_all(run_dir):
            print(f"chart: {p}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=[m.value for m in Mode], default=Mode.REPLAY.value)
    ap.add_argument("--systems", default="all", help=f"'all' or comma list of {ALL_POLICIES}")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--data-root", type=Path, default=None,
                    help="checkout holding training/cache (read-only)")  # fmt: skip
    ap.add_argument("--pipeline", default=None, help="override pipeline.factory (module:function)")
    ap.add_argument("--limit", type=int, default=None, help="first N sampled prompts (pilot)")
    ap.add_argument("--offset", type=int, default=0, help="skip the first N sampled prompts")
    ap.add_argument(
        "--exclude",
        type=Path,
        default=None,
        help="JSON list of item ids to skip (e.g. the tuning split, D-032)",
    )
    ap.add_argument("--name", default=None, help="run name (default: bench.run_name)")
    ap.add_argument("--items", type=Path, default=None,
                    help="frozen item file instead of the SPROUT sample (D-037)")  # fmt: skip
    ap.add_argument("--max-usd", type=float, default=None, help="override live.max_usd")
    ap.add_argument("--chunk", type=int, default=None,
                    help="live: all policies per N-prompt chunk; stop at cap")  # fmt: skip
    ap.add_argument("--dry-run", action="store_true", help="live: print the cost estimate, exit")
    ap.add_argument("--no-charts", action="store_true")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
