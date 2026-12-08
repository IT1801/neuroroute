"""DAG UI data endpoints, served by the API (D-028; ported from the old Vite dev plugin).

  GET /api/stream/pipeline[?source=auto|live|simulated]   SSE: hello, then request/span/trace
  GET /api/stream/training                                SSE: snapshot, re-sent on change

Simulated mode runs in the browser (ui/src/pipeline/simulator.ts): the server only sends
`hello`, which carries the simulator config. Live mode tails `live.spans_path` (only new
lines, like before). Config: config/base/dag_ui.yaml and models.yaml.
"""

from __future__ import annotations

import asyncio
import calendar
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from neuroroute.core.clock import Clock, SystemClock
from neuroroute.core.config import ResolvedPaths

DAG_UI = "dag_ui.yaml"
MODELS = "models.yaml"
PING_S = 15.0
_MS_PER_S = 1000.0


def _read_yaml(p: Path) -> dict[str, Any]:
    data = yaml.safe_load(p.read_text())
    return data if isinstance(data, dict) else {}


def _measured_router_latency(runs_dir: Path) -> tuple[str, float, float] | None:
    """Latest sprout-lgbm-v* report with latency.router_total (same rule as before)."""
    if not runs_dir.is_dir():
        return None
    for run in sorted(
        (d.name for d in runs_dir.iterdir() if re.match(r"^sprout-lgbm-v\d", d.name)), reverse=True
    ):
        f = runs_dir / run / "report.json"
        try:
            total = json.loads(f.read_text())["latency"]["router_total"]
            return run, float(total["p50_ms"]), float(total["p95_ms"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def load_ui_config(paths: ResolvedPaths) -> dict[str, Any]:
    ui = _read_yaml(paths.config(DAG_UI))
    models_yaml = _read_yaml(paths.config(MODELS))
    models: dict[str, dict[str, Any]] = {}
    for role, m in {
        **(models_yaml.get("extra_roles") or {}),
        **(models_yaml.get("roles") or {}),
    }.items():
        models[role] = {
            k: m.get(k) for k in ("model", "family", "price_in_per_mtok", "price_out_per_mtok")
        }
    for role, m in (ui.get("extra_roles") or {}).items():
        if role in models:
            continue
        base = models.get(m.get("price_as", ""), {})
        models[role] = {
            "model": m.get("model"),
            "family": m.get("family"),
            "price_in_per_mtok": m.get("price_in_per_mtok", base.get("price_in_per_mtok", 0)),
            "price_out_per_mtok": m.get("price_out_per_mtok", base.get("price_out_per_mtok", 0)),
        }
    sim = ui["simulator"]
    measured = None
    if sim.get("estimator", {}).get("measured_from") == "train_lgbm":
        measured = _measured_router_latency(paths.data(ui["training"]["runs_dir"]))
        if measured:
            sim["estimator"]["p50_ms"], sim["estimator"]["p95_ms"] = measured[1], measured[2]
    q = ui["query"]
    examples = [q["greeting"]] if q.get("greeting") else []
    ex_file = paths.repo(q["examples_path"]) if q.get("examples_path") else None
    if ex_file is not None and ex_file.exists():
        examples += [e["prompt"] for e in json.loads(ex_file.read_text())]
    ui["examples"] = examples
    ui["models"] = models
    ui["estimator_measured_from"] = measured[0] if measured else None
    return ui


def _spans_file(cfg: dict[str, Any], paths: ResolvedPaths) -> Path:
    return paths.output(cfg["live"]["spans_path"])


def choose_source(
    cfg: dict[str, Any], paths: ResolvedPaths, override: str | None, clock: Clock | None = None
) -> tuple[str, str]:
    want = override or cfg["live"]["source"]
    rel = cfg["live"]["spans_path"]
    if want == "simulated":
        return "simulated", "source=simulated"
    if want == "live":
        return "live", f"tailing {rel}"
    f = _spans_file(cfg, paths)
    if f.exists():
        age = (clock or SystemClock()).wall_ms() / _MS_PER_S - f.stat().st_mtime
        if age <= cfg["live"]["fresh_seconds"]:
            return "live", f"tailing {rel}"
        return "simulated", f"{rel} idle for {round(age)}s"
    return "simulated", f"no pipeline output at {rel} yet"


def hello(cfg: dict[str, Any], source: str, reason: str) -> dict[str, Any]:
    w, sim = cfg["weights"], cfg["simulator"]
    return {
        "source": source,
        "reason": reason,
        "weights": {k: w[k] for k in ("w_traffic", "w_cost", "w_risk")},
        "criticality": w["criticality"],
        "label_top_k": w["label_top_k"],
        "estimator_label": sim["estimator"]["label"],
        "estimator_measured": cfg["estimator_measured_from"],
        "models": cfg["models"],
        "tools": list(sim["tools"].keys()),
        "scenarios": [{"id": k, "label": v["label"]} for k, v in sim["scenarios"].items()],
        "query": {k: cfg["query"][k] for k in ("default_mode", "history_max")},
        "examples": cfg.get("examples", []),
        "live_requires_passcode": cfg.get("live_requires_passcode", False),
        "arrivals_per_second": sim["arrivals_per_second"],
        "max_arrivals_per_second": sim["max_arrivals_per_second"],
        # The browser runs the simulator from this (D-028).
        "simulator": sim,
    }


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _classify(line: str) -> tuple[str, Any] | None:
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("type") == "request" and obj.get("request_id"):
        return "request", obj
    if isinstance(obj.get("span_id"), str):
        return "span", {"meta": {}, **obj}
    if isinstance(obj.get("tier_path"), list):
        return "trace", obj
    return None


def _size(f: Path) -> int | None:
    try:
        return f.stat().st_size
    except OSError:
        return None


def _read(f: Path, start: int, end: int) -> str:
    with f.open("rb") as fh:
        fh.seek(start)
        return fh.read(end - start).decode("utf-8", errors="replace")


async def tail_events(f: Path, poll_s: float) -> AsyncGenerator[tuple[str, Any] | None]:
    """New lines only, from the current end of the file; restarts on truncation.

    Yields None after each idle poll, so the caller can ping and check for disconnects
    without cancelling the generator. File access is small and local (stat + one read).
    """
    offset = _size(f) or 0
    partial = ""
    while True:
        await asyncio.sleep(poll_s)
        size = _size(f)
        if size is None:
            yield None
            continue
        if size < offset:
            offset, partial = 0, ""
        if size == offset:
            yield None
            continue
        chunk = _read(f, offset, size)
        offset = size
        lines = (partial + chunk).split("\n")
        partial = lines.pop()
        for line in lines:
            if line.strip() and (ev := _classify(line)):
                yield ev


# ------------------------------------------------------------------ training snapshot


def _num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _classify_run(run_id: str, r: dict[str, Any]) -> str | None:
    if r.get("jev_call_stats"):
        return "jev_eval"
    if r.get("fidelity_vs_torch"):
        return "onnx_router"
    if "live-check" in run_id:
        return "live_check"
    if re.search(r"lgbm-tune.*seeds", run_id):
        return "tune_seeds"
    if "lgbm-tune" in run_id:
        return "tune_lgbm"
    if run_id.startswith("sprout-lgbm-"):
        return "train_lgbm"
    if re.match(r"^sprout-(tier|improve)-", run_id):
        return "train_tier"
    return None


def _metrics(script: str, r: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    m: list[dict[str, Any]] = []
    usd = 0.0

    def push(label: str, value: Any, fmt: str) -> None:
        if _num(value):
            m.append({"label": label, "value": value, "fmt": fmt})

    if script == "train_lgbm":
        s = _get(r, "heads", "small_suffices", "estimators", "lgbm", "calibrated")
        md = _get(r, "heads", "medium_suffices", "estimators", "lgbm", "calibrated")
        push("AUC small", _get(s, "auc"), "auc")
        push("AUC medium", _get(md, "auc"), "auc")
        push("ECE small", _get(s, "ece"), "auc")
        push("router p95", _get(r, "latency", "router_total", "p95_ms"), "ms")
    elif script == "train_tier":
        h = _get(r, "heads", "small_suffices", "estimators", "probe_logreg", "calibrated")
        t = _get(r, "heads", "tier", "estimators", "probe_logreg", "calibrated") or _get(
            r, "estimators", "probe_logreg", "calibrated"
        )
        push("AUC small", _get(h, "auc"), "auc")
        push("tier acc", _get(t, "accuracy"), "pct")
        push("ECE tier", _get(t, "ece"), "auc")
    elif script == "tune_lgbm":
        push("AUC small", _get(r, "heads", "small_suffices", "final", "tuned", "auc_eval"), "auc")
        push("AUC medium", _get(r, "heads", "medium_suffices", "final", "tuned", "auc_eval"), "auc")
    elif script == "tune_seeds":
        k = _get(r, "heads", "small_suffices", "chosen")
        push("seeds small", k, "int")
        push("seeds medium", _get(r, "heads", "medium_suffices", "chosen"), "int")
        push("AUC small", _get(r, "heads", "small_suffices", "final", str(k), "auc_eval"), "auc")
    elif script == "onnx_router":
        best = _get(r, "results", "onnx/int8/L128")
        push("int8 size", _get(r, "onnx_size_mb", "int8"), "mb")
        push("int8 cos", _get(r, "fidelity_vs_torch", "int8", "mean_cos"), "auc")
        push("AUC small", _get(best, "heads", "small_suffices", "auc"), "auc")
        push("router p95", _get(best, "latency", "router_total", "p95_ms"), "ms")
    elif script == "jev_eval":
        # D-030 / D-033: these runs used local stand-ins (laya, startlux), never the Jev API.
        # Nothing was billed (usd stays 0) and the latencies are the stand-ins', not Jev's.
        stats = [x for x in (r.get("jev_call_stats") or {}).values() if isinstance(x, dict)]
        push("calls", sum(x.get("calls", 0) or 0 for x in stats), "int")
        p50 = max([x.get("latency_p50_ms", 0) or 0 for x in stats], default=0)
        p95 = max([x.get("latency_p95_ms", 0) or 0 for x in stats], default=0)
        push("stand-in p50 max", p50, "ms")
        push("stand-in p95 max", p95, "ms")
        push("V1 router AUC", _get(r, "systems", "ours", "heads", "small_suffices", "auc"), "auc")
    elif script == "live_check":
        push("billed", r.get("total_usd"), "usd")
        usd = float(r["total_usd"]) if _num(r.get("total_usd")) else 0.0
    return m, usd


def _run_ts(run_id: str, fallback_ms: float) -> float:
    mt = re.search(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$", run_id)
    if not mt:
        return fallback_ms
    y, mo, d, h, mi, s = (int(x) for x in mt.groups())
    return calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0)) * 1000.0


def training_fingerprint(cfg: dict[str, Any], paths: ResolvedPaths) -> str:
    runs = paths.data(cfg["training"]["runs_dir"])
    if not runs.is_dir():
        return ""
    parts = []
    for d in sorted(runs.iterdir()):
        f = d / "report.json"
        if f.exists():
            parts.append(f"{d.name}:{f.stat().st_mtime}")
    return "|".join(parts)


def _count(dir_: Path, pattern: str) -> int:
    return sum(1 for f in dir_.glob(pattern)) if dir_.is_dir() else 0


def scan_training(
    cfg: dict[str, Any], paths: ResolvedPaths, clock: Clock | None = None
) -> dict[str, Any]:
    tcfg = cfg["training"]
    runs_dir = paths.data(tcfg["runs_dir"])
    runs: list[dict[str, Any]] = []
    if runs_dir.is_dir():
        for d in runs_dir.iterdir():
            f = d / "report.json"
            if not f.exists():
                continue
            try:
                r = json.loads(f.read_text())
            except (OSError, ValueError):
                continue  # mid-write; next poll
            if not isinstance(r, dict) or not (script := _classify_run(d.name, r)):
                continue
            metrics, usd = _metrics(script, r)
            runs.append(
                {
                    "run_id": d.name,
                    "script": script,
                    "ts": _run_ts(d.name, f.stat().st_mtime * 1000),
                    "total_seconds": r.get("total_seconds")
                    if _num(r.get("total_seconds"))
                    else None,
                    "usd": usd,
                    "rows": r.get("rows_used", r.get("rows")),
                    "metrics": metrics,
                    "stub": r.get("stub") is True,
                }
            )
    runs.sort(key=lambda x: x["ts"])
    try:
        mf = json.loads(paths.data(tcfg["manifest_path"]).read_text())
        heads = len(mf["heads"]) if isinstance(mf.get("heads"), list) else 0
    except (OSError, ValueError, AttributeError):
        heads = 0
    cache = paths.data("training/cache")
    labels = cache / "sprout_labels.parquet"
    jev_rows = 0
    if (cache / "jev").is_dir():
        for jf in (cache / "jev").glob("*.jsonl"):
            with jf.open("rb") as fh:
                jev_rows += sum(1 for _ in fh)
    w = cfg["weights"]
    return {
        "runs": runs,
        "manifest_heads": heads,
        "files": {
            "sprout_parquets": _count(cache / "sprout", "*.parquet"),
            "labels_mb": round(labels.stat().st_size / 1e6, 1) if labels.exists() else None,
            "embedding_files": _count(cache / "embeddings", "*.npy"),
            "jev_cache_rows": jev_rows,
        },
        "weights": {
            "w_traffic": w["w_traffic"],
            "w_cost": w["w_cost"],
            "w_risk": w["w_risk"],
            "criticality": tcfg.get("criticality") or {},
        },
        "generated_at": (clock or SystemClock()).wall_ms(),
    }


# ------------------------------------------------------------------ routes


def ui_router(
    paths: ResolvedPaths, live_requires_passcode: bool, clock: Clock | None = None
) -> APIRouter:
    router = APIRouter()
    clk = clock or SystemClock()

    def config() -> dict[str, Any]:
        # Re-read per stream so config edits apply without a restart (as before).
        cfg = load_ui_config(paths)
        cfg["live_requires_passcode"] = live_requires_passcode
        return cfg

    def stream(gen: AsyncIterator[str]) -> StreamingResponse:
        return StreamingResponse(
            gen, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @router.get("/api/stream/pipeline")
    async def pipeline(request: Request, source: str | None = None) -> StreamingResponse:
        cfg = config()
        src, reason = choose_source(cfg, paths, source, clk)

        async def gen() -> AsyncIterator[str]:
            yield _sse("hello", hello(cfg, src, reason))
            if src != "live":
                while not await request.is_disconnected():
                    await asyncio.sleep(PING_S)
                    yield ": ping\n\n"
                return
            last = clk.monotonic_ms()
            async for item in tail_events(_spans_file(cfg, paths), cfg["live"]["poll_ms"] / 1000):
                if await request.is_disconnected():
                    return
                if item is not None:
                    yield _sse(*item)
                    last = clk.monotonic_ms()
                elif clk.monotonic_ms() - last >= PING_S * _MS_PER_S:
                    yield ": ping\n\n"
                    last = clk.monotonic_ms()

        return stream(gen())

    @router.get("/api/stream/training")
    async def training(request: Request) -> StreamingResponse:
        cfg = config()

        async def gen() -> AsyncIterator[str]:
            fp = training_fingerprint(cfg, paths)
            yield _sse("snapshot", scan_training(cfg, paths, clk))
            poll = cfg["training"]["poll_ms"] / 1000
            while not await request.is_disconnected():
                await asyncio.sleep(poll)
                now = training_fingerprint(cfg, paths)
                if now != fp:
                    fp = now
                    yield _sse("snapshot", scan_training(cfg, paths, clk))
                else:
                    yield ": ping\n\n"

        return stream(gen())

    return router
