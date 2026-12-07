"""docs/08 charts from a run directory (matplotlib, static PNG for the README/deck).

Implemented: cost–quality scatter, tier mix by source, latency CDF, reliability diagram
(only when a NeuroRoute policy ran). Not yet: escalation Sankey.
Every chart title carries the mode, and replay latency is labelled ESTIMATED.

Run:  python -m bench.reporting.charts runs/bench-<name>-<ts>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bench.core.contracts import ItemOutcome  # noqa: E402
from bench.reporting.report import POLICY_LABELS, BenchReport  # noqa: E402

# Reference palette (dataviz skill, light mode): categorical slots in fixed order,
# a sequential blue ramp for ordered tiers, recessive inks for text and baselines.
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
TIER_RAMP = {"T0": "#cfe3fa", "T1": "#8dbcf0", "T2": "#4b93e6", "T3": "#1a5fb0"}
NEUTRAL = "#9c9c9c"
# Brief's per-tier latency targets (docs/00): T1 120 ms, T2 600 ms, T3 2500 ms.
TARGETS_MS = {"T1": 120, "T2": 600, "T3": 2500}


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _mode_tag(r: BenchReport) -> str:
    return "REPLAY (SPROUT stored answers)" if r.mode == "replay" else "LIVE"


def cost_quality(r: BenchReport, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    _style(ax)
    for key, label in POLICY_LABELS.items():
        p = r.policies.get(key)
        if p is None or p.mean_score.value is None or p.cost_per_1k_usd.value is None:
            continue
        ours = key.startswith("neuroroute")
        c = SERIES[0] if ours else NEUTRAL
        x, y = p.cost_per_1k_usd, p.mean_score
        ax.errorbar(
            x.value, y.value,
            xerr=[[x.value - (x.lo or x.value)], [(x.hi or x.value) - x.value]],
            yerr=[[y.value - (y.lo or y.value)], [(y.hi or y.value) - y.value]],
            fmt="o", ms=8, color=c, ecolor=c, elinewidth=1.2, capsize=0,
            markeredgecolor="white", markeredgewidth=2, zorder=3,
        )  # fmt: skip
        ax.annotate(label.strip("*"), (x.value, y.value), xytext=(8, 6),
                    textcoords="offset points", fontsize=9, color=INK)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1k requests, USD (log scale)", color=INK_2, fontsize=9)
    ax.set_ylabel(f"Mean judge score (pass ≥ {r.pass_threshold})", color=INK_2, fontsize=9)
    ax.set_title(f"Cost vs quality — {_mode_tag(r)}, n={r.sample.n}, 95% CI",
                 color=INK, fontsize=11, loc="left")  # fmt: skip
    fig.tight_layout()
    path = out / "cost_quality.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def tier_mix_by_source(r: BenchReport, outcomes: list[ItemOutcome], out: Path) -> Path | None:
    rows = [o for o in outcomes if o.policy == "neuroroute"]
    if not rows:
        return None
    sources = sorted({o.source for o in rows})
    tiers = [t for t in TIER_RAMP if any(o.final_tier == t for o in rows)]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(sources) + 1.5), dpi=150)
    _style(ax)
    left = np.zeros(len(sources))
    for t in tiers:
        share = np.array([
            np.mean([o.final_tier == t for o in rows if o.source == s]) for s in sources
        ])  # fmt: skip
        ax.barh(sources, share, left=left, color=TIER_RAMP[t], label=t,
                edgecolor="white", linewidth=2)  # fmt: skip
        left += share
    ax.set_xlim(0, 1)
    ax.legend(ncol=len(tiers), frameon=False, fontsize=9, loc="lower right",
              bbox_to_anchor=(1, 1))  # fmt: skip
    ax.set_title(f"NeuroRoute final tier by source — {_mode_tag(r)}", color=INK,
                 fontsize=11, loc="left", pad=24)  # fmt: skip
    fig.tight_layout()
    path = out / "tier_mix_by_source.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def latency_cdf(r: BenchReport, outcomes: list[ItemOutcome], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    _style(ax)
    i = 0
    for key, label in POLICY_LABELS.items():
        lat = np.sort([o.latency_ms for o in outcomes if o.policy == key
                       and not np.isnan(o.latency_ms)])  # fmt: skip
        if lat.size == 0:
            continue
        y = np.arange(1, lat.size + 1) / lat.size
        c = SERIES[i % len(SERIES)]
        ax.step(lat, y, where="post", color=c, linewidth=2, label=label.strip("*"))
        i += 1
    for t, ms in TARGETS_MS.items():
        ax.axvline(ms, color=INK_2, linewidth=0.8, linestyle="--")
        ax.text(ms, 1.01, f"{t} {ms} ms", fontsize=8, color=INK_2, ha="center")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("End-to-end latency, ms (log scale)", color=INK_2, fontsize=9)
    ax.set_ylabel("Share of requests", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    title = "Latency CDF — LIVE, measured"
    if r.mode == "replay":
        title = "Latency CDF — REPLAY: ESTIMATED from stored tokens, not measured"
    ax.set_title(title, color=INK, fontsize=10, loc="left", pad=16)
    fig.tight_layout()
    path = out / "latency_cdf.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def reliability(r: BenchReport, outcomes: list[ItemOutcome], out: Path, bins: int) -> Path | None:
    rows = [o for o in outcomes if o.policy == "neuroroute" and o.confidence is not None
            and o.score is not None]  # fmt: skip
    if not rows:
        return None
    conf = np.array([o.confidence for o in rows], dtype=float)
    ok = np.array([o.score >= r.pass_threshold for o in rows], dtype=float)  # type: ignore[operator]
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = which == b
        if m.any():
            xs.append(conf[m].mean())
            ys.append(ok[m].mean())
            ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=1, linestyle="--")
    ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=2)  # fmt: skip
    ax.set_xlabel("Fused confidence (Response.confidence)", color=INK_2, fontsize=9)
    ax.set_ylabel(f"Observed pass rate (≥ {r.pass_threshold})", color=INK_2, fontsize=9)
    ax.set_title(f"Reliability — {_mode_tag(r)}", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    path = out / "reliability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def render_all(run_dir: Path, reliability_bins: int = 10) -> list[Path]:
    """reliability_bins: docs/08 "Reliability curve … 10 bins"."""
    r = BenchReport.model_validate_json((run_dir / "report.json").read_text())
    # Failed calls (e.g. HTTP 429) are written with latency_ms = None and are not charted;
    # the report lists them as unscored.
    lines = (run_dir / "scores.jsonl").read_text().splitlines()
    rows = [json.loads(ln) for ln in lines if ln.strip()]
    outcomes = [ItemOutcome.model_validate(d) for d in rows if d.get("latency_ms") is not None]
    out = run_dir / "charts"
    out.mkdir(exist_ok=True)
    made = [
        cost_quality(r, out),
        tier_mix_by_source(r, outcomes, out),
        latency_cdf(r, outcomes, out),
        reliability(r, outcomes, out, reliability_bins),
    ]
    return [p for p in made if p is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    for p in render_all(ap.parse_args().run_dir):
        print(p)


if __name__ == "__main__":
    main()
