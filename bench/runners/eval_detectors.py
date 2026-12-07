"""Evaluate the V0 heuristic risk and tool detectors on the labelled DRAFT subsets.

    PYTHONPATH=src:. python -m bench.runners.eval_detectors            # shared ONNX encoder
    PYTHONPATH=src:. python -m bench.runners.eval_detectors --misses   # also list every error

The encoder is the ONE shared encoder the runtime uses: the trained router artifact's
bge-small (runtime.yaml `estimator.router_dir`, or --router-dir). Without it the detectors
run on rules only, as they would at runtime.

The labelled sets (bench/datasets/subsets/{tools,risk}/) and the example prompts are
unreviewed drafts, so every number printed here is labelled as such: it checks that the
code works and shows where the rules miss. It is NOT a result (D-012) until the user has
reviewed the data.

A tool counts as predicted when P(tool) >= prefetch.min_probability (config/base/tools.yaml).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import yaml

from neuroroute.core.clock import SystemClock
from neuroroute.core.contracts.enums import Risk, RunMode, ToolName
from neuroroute.core.contracts.request import Request
from neuroroute.core.errors import ConfigError
from neuroroute.core.sink import NullSink

# Evaluating the concrete V0 detectors is this script's purpose (like api/deps.py wiring).
from neuroroute.pipeline.estimator.heuristic import (
    NO_SHARED_ENCODER,
    HeuristicRiskAssessor,
    HeuristicToolPredictor,
    LoadedEncoder,
    RiskExamplesConfig,
    ToolExamplesConfig,
)
from neuroroute.pipeline.planner.prefetch import PrefetchConfig
from neuroroute.pipeline.signals.lexicon import Lexicon, LexiconConfig
from neuroroute.runtime import make_context
from neuroroute.settings import load_settings

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "config" / "base"
TOOLS_SET = ROOT / "bench" / "datasets" / "subsets" / "tools" / "tools_v0.yaml"
RISK_SET = ROOT / "bench" / "datasets" / "subsets" / "risk" / "risk_v0.yaml"
BANNER = "UNREVIEWED DRAFT DATA — NOT A RESULT"


def _items(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(data["items"])


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _shared_encoder(router_dir: Path | None, timeout_ms: int) -> LoadedEncoder:
    from neuroroute.artifacts.router import load_router

    st = load_settings(resolve_router_knob=False)
    d = router_dir or st.paths.data(st.cfg.runtime.estimator.router_dir)
    try:
        enc = load_router(d).encoder
    except (ConfigError, OSError) as exc:
        return LoadedEncoder(None, timeout_ms, f"{NO_SHARED_ENCODER}: {exc}")
    return LoadedEncoder(enc, timeout_ms)


async def evaluate(show_misses: bool, router_dir: Path | None) -> None:
    lex = Lexicon(LexiconConfig.from_yaml(CFG / "lexicon.yaml"))
    risk_cfg = RiskExamplesConfig.from_yaml(CFG / "risk_examples.yaml")
    tool_cfg = ToolExamplesConfig.from_yaml(CFG / "tool_examples.yaml")
    cut = PrefetchConfig.from_yaml(CFG / "tools.yaml").min_probability
    enc = _shared_encoder(router_dir, risk_cfg.encoder.encode_timeout_ms)
    print(f"encoder: {'shared ONNX ' + enc.encoder.name if enc.encoder else enc.reason}")
    risk = await HeuristicRiskAssessor.create(lex, risk_cfg, enc)
    tools = await HeuristicToolPredictor.create(lex, tool_cfg, enc)
    req = Request(id="eval", text="", received_at=0.0)
    st = load_settings(resolve_router_knob=False)
    ctx = make_context(st.cfg, RunMode.LIVE, SystemClock(), NullSink(), req)

    # ---- tools
    names = sorted(tool_cfg.examples)
    counts = {t: [0, 0, 0] for t in names}  # tp, fp, fn
    misses: list[str] = []
    exact = 0
    tool_items = _items(TOOLS_SET)
    for it in tool_items:
        probs = await tools.predict(it["text"], ctx)
        pred = {t for t, p in probs.items() if p >= cut}
        gold = {ToolName(t) for t in it["tools"]}
        exact += pred == gold
        for t in names:
            counts[t][0] += t in pred and t in gold
            counts[t][1] += t in pred and t not in gold
            counts[t][2] += t not in pred and t in gold
        if pred != gold:
            shown = {str(t): f"{p:.2f}" for t, p in probs.items()}
            misses.append(
                f"  gold={sorted(map(str, gold))} pred={sorted(map(str, pred))} "
                f"p={shown}  {it['text']!r}"
            )

    print(f"\n=== Tool detection — {BANNER} ===")
    print(f"{len(tool_items)} prompts, predicted when P >= {cut}")
    print(f"{'tool':12s} {'prec':>6s} {'recall':>6s} {'f1':>6s} {'support':>7s}")
    for t in names:
        tp, fp, fn = counts[t]
        p, r, f = _prf(tp, fp, fn)
        print(f"{t:12s} {p:6.2f} {r:6.2f} {f:6.2f} {tp + fn:7d}")
    print(f"exact tool-set match: {exact}/{len(tool_items)}")
    if show_misses:
        print("errors:")
        print("\n".join(misses))

    # ---- risk
    levels = [Risk.LOW, Risk.MEDIUM, Risk.HIGH]
    conf: dict[tuple[Risk, Risk], int] = {}
    rmiss: list[str] = []
    risk_items = _items(RISK_SET)
    for it in risk_items:
        g = await risk.assess(it["text"], ctx)
        gold = Risk(it["risk"])
        conf[(gold, g.value)] = conf.get((gold, g.value), 0) + 1
        if g.value != gold:
            rmiss.append(f"  gold={gold} pred={g.value} conf={g.confidence:.2f}  {it['text']!r}")

    print(f"\n=== Risk detection — {BANNER} ===")
    print(f"{len(risk_items)} prompts. Confusion (rows gold, cols predicted):")
    print(" " * 8 + "".join(f"{lv:>8s}" for lv in levels))
    for gl in levels:
        print(f"{gl:8s}" + "".join(f"{conf.get((gl, pl), 0):8d}" for pl in levels))
    for lv in levels:
        tp = conf.get((lv, lv), 0)
        fp = sum(conf.get((g, lv), 0) for g in levels if g != lv)
        fn = sum(conf.get((lv, p), 0) for p in levels if p != lv)
        p, r, f = _prf(tp, fp, fn)
        print(f"{lv:8s} prec {p:.2f} recall {r:.2f} f1 {f:.2f}")
    under = sum(n for (g, p), n in conf.items() if levels.index(p) < levels.index(g))
    print(f"under-routed (predicted below gold, the dangerous error): {under}/{len(risk_items)}")
    if show_misses:
        print("errors:")
        print("\n".join(rmiss))
    print(f"\n{BANNER}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--misses", action="store_true", help="list every misclassified prompt")
    ap.add_argument(
        "--router-dir",
        type=Path,
        default=None,
        help="neutral router artifact holding the shared encoder (default: runtime.yaml)",
    )
    args = ap.parse_args()
    asyncio.run(evaluate(args.misses, args.router_dir))


if __name__ == "__main__":
    main()
