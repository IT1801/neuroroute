"""UI data endpoints moved into the API (D-028): source choice, span tail, training scan,
live passcode and rate limit."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import neuroroute.api.app as api
from neuroroute.api.ui_data import choose_source, scan_training, tail_events
from neuroroute.core.config import ResolvedPaths
from tests.unit.test_api import built  # noqa: F401 - fixture: fake runtimes


def _paths(tmp: Path) -> ResolvedPaths:
    return ResolvedPaths(repo_root=tmp, data_root=tmp, output_root=tmp)


CFG = {"live": {"spans_path": "spans.jsonl", "source": "auto", "fresh_seconds": 120}}


def test_source_auto_follows_file_freshness(tmp_path: Path) -> None:
    p = _paths(tmp_path)
    assert choose_source(CFG, p, None)[0] == "simulated"  # no file yet
    f = tmp_path / "spans.jsonl"
    f.write_text("{}\n")
    assert choose_source(CFG, p, None)[0] == "live"
    old = time.time() - 1000
    os.utime(f, (old, old))
    src, reason = choose_source(CFG, p, None)
    assert src == "simulated" and "idle" in reason
    assert choose_source(CFG, p, "live")[0] == "live"  # explicit choice wins


def test_tail_yields_only_new_complete_lines(tmp_path: Path) -> None:
    f = tmp_path / "spans.jsonl"
    f.write_text(json.dumps({"span_id": "old"}) + "\n")

    async def run() -> list[tuple[str, dict[str, object]]]:
        gen = tail_events(f, 0.01)
        out: list[tuple[str, dict[str, object]]] = []
        assert await anext(gen) is None  # tail starts at the current end of the file
        with f.open("a") as fh:
            fh.write(json.dumps({"type": "request", "request_id": "r1"}) + "\n")
            fh.write(json.dumps({"span_id": "s1"}) + "\n")
            fh.write('{"tier_path": ["T0"]')  # partial line: not yet
        for _ in range(5):
            item = await anext(gen)
            if item is not None:
                out.append(item)
        with f.open("a") as fh:
            fh.write("}\n")
        for _ in range(5):
            item = await anext(gen)
            if item is not None:
                out.append(item)
        await gen.aclose()
        return out

    events = asyncio.run(run())
    assert [e for e, _ in events] == ["request", "span", "trace"]
    assert events[1][1] == {"meta": {}, "span_id": "s1"}  # meta defaulted, old line skipped


def test_training_scan_reads_reports(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "sprout-lgbm-v6-20261203T211201Z"
    run.mkdir(parents=True)
    report = {
        "heads": {"small_suffices": {"estimators": {"lgbm": {"calibrated": {"auc": 0.8}}}}},
        "latency": {"router_total": {"p95_ms": 26.0}},
        "total_seconds": 12.0,
    }
    (run / "report.json").write_text(json.dumps(report))
    (tmp_path / "runs" / "junk").mkdir()
    cfg = {
        "training": {
            "runs_dir": "runs",
            "manifest_path": "artifacts/manifest.json",
            "jev_price_in_per_mtok": 0.042,
        },
        "weights": {"w_traffic": 0.6, "w_cost": 0.25, "w_risk": 0.15},
    }
    snap = scan_training(cfg, _paths(tmp_path))
    (r,) = snap["runs"]
    assert r["script"] == "train_lgbm" and r["total_seconds"] == 12.0
    assert {m["label"]: m["value"] for m in r["metrics"]} == {"AUC small": 0.8, "router p95": 26.0}
    assert snap["manifest_heads"] == 0  # missing manifest is not an error


def test_live_needs_passcode_and_is_rate_limited(
    built: list[object],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROROUTE_LIVE_PASSCODE", "s3cret")
    with TestClient(api.create_app()) as c:
        body = {"text": "hi", "mode": "live"}
        assert c.post("/v1/ask", json=body).status_code == 403
        assert c.post("/v1/ask", json=body, headers={"x-live-passcode": "no"}).status_code == 403
        assert c.post("/v1/ask", json={"text": "hi"}).status_code == 200  # replay stays open
        ok = [
            c.post("/v1/ask", json=body, headers={"x-live-passcode": "s3cret"}).status_code
            for _ in range(11)
        ]
    assert ok[:10] == [200] * 10 and ok[10] == 429  # api.yaml: 10 per minute


def test_rate_limit_windows() -> None:
    rl = api._RateLimit(per_minute=2, per_day=3)
    assert rl.take() is None and rl.take() is None
    assert "minute" in (rl.take() or "")
    rl.windows[0][2].clear()  # a minute later
    assert rl.take() is None
    rl.windows[0][2].clear()
    assert "day" in (rl.take() or "")
