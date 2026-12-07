"""Golden: real SPROUT eval prompts end to end in REPLAY mode (no network).

Real pieces: the trained LightGBM router (v6-knn, 98% knob) served from the neutral
artifact with the ONNX encoder (no torch), SPROUT's stored answers, the replay verifier
stand-in, the JSONL sink. Faked: risk (NONE) and tool need (none), which
belong to Agent 2 and are not merged yet.

Needs the gitignored data: SPROUT parquets under NEUROROUTE_DATA_ROOT and the neutral router
artifact (training/export/export_router.py) at runtime.estimator.router_dir or
NEUROROUTE_ROUTER_DIR; skipped when absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.core.contracts import RunMode, Status, Tier
from neuroroute.core.errors import ReplayMiss
from neuroroute.runtime import Overrides, build_runtime
from neuroroute.settings import Settings, load_settings
from tests.pipeline_fakes import FixedRisk, FixedTools

pytestmark = pytest.mark.golden

# Picked from SPROUT's test split (= our eval) by their stored scores and the router's choice:
# (prompt, expected tier_path, expected status, SPROUT scores T1/T2/T3)
CASES = [
    # Router: P(T1 good)=0.9916 >= 0.99 -> T1; llama-3.1-8b scored 1.0 -> PASS.
    # Given WITHOUT SPROUT's trailing newline: exercises outer-whitespace matching.
    ("How do lysosomal enzymes degrade proteins in human cells?", [Tier.T1], Status.OK),
    # T1 scored 0.7 -> FAIL -> T2 (gpt-4o-mini) scored 0.9 -> PASS.
    (
        "Which polymer-based membrane material(s) show the best performance for removing "
        "heavy metals from wastewater in the context of water treatment?\n",
        [Tier.T1, Tier.T2],
        Status.OK,
    ),
    # Router: P(T1)=0.58, P(T2)=0.83 < 0.94 -> T3; gpt-4o scored 0.4 -> FAIL -> returned
    # unverified (D-032; was an abstention under D-010).
    ("Compose a list of 18 words that start with 'dis'\n", [Tier.T3], Status.UNVERIFIED),
]


def _settings(tmp: Path) -> Settings:
    try:
        st = load_settings()
    except Exception as e:  # noqa: BLE001 — missing data -> skip, not fail
        pytest.skip(f"router report not available: {e}")
    sprout = st.paths.data(st.cfg.runtime.replay.sprout_dir)
    art = st.paths.data(st.cfg.runtime.estimator.router_dir)
    if not sprout.exists() or not art.exists():
        pytest.skip("SPROUT data / router artifact not under NEUROROUTE_DATA_ROOT")
    return Settings(
        cfg=st.cfg,
        paths=st.paths.model_copy(update={"output_root": tmp}),
        config_sha=st.config_sha,
        git_sha=st.git_sha,
    )


async def test_replay_routes_end_to_end(tmp_path: Path) -> None:
    st = _settings(tmp_path)
    assert st.cfg.thresholds.planner.router_knob is not None
    assert (st.cfg.thresholds.planner.router_knob.a, st.cfg.thresholds.planner.router_knob.b) == (
        0.99,
        0.94,  # D-032 override (D-026 had 0.95; 0.85 from the router report)
    )
    rt = await build_runtime(
        RunMode.REPLAY,
        st,
        overrides=Overrides(risk=FixedRisk(), tool_predictor=FixedTools()),
    )
    for text, path, status in CASES:
        resp, trace = await rt.run_with_trace(rt.new_request(text))
        assert resp.tier_path == path, (text, trace.tier_choice)
        assert resp.status is status
        assert resp.latency_estimated and resp.mode is RunMode.REPLAY
        assert resp.final_tier is path[-1]
        assert resp.final_model == trace.attempts[-1].draft.model
        for a in trace.attempts:
            v = a.confidence.verdict
            assert v is not None and v.stand_in and v.reason.startswith("replay stand-in")
            assert a.draft.replay is not None and a.draft.usd > 0
        models = [s for s in trace.spans if s.kind.value == "model"]
        assert all(s.meta["latency_source"] == "estimated" for s in models)

    with pytest.raises(ReplayMiss):
        await rt.run_with_trace(rt.new_request("this is certainly not a SPROUT prompt 12345"))

    lines = [json.loads(x) for x in (tmp_path / "runs/live/spans.jsonl").read_text().splitlines()]
    traces = [x for x in lines if "tier_path" in x]
    assert [t["tier_path"] for t in traces] == [["T1"], ["T1", "T2"], ["T3"], []]
    assert [t["final_status"] for t in traces] == ["ok", "ok", "unverified", "error"]
    assert sum(1 for x in lines if x.get("type") == "request") == 4
    nodes = {x["meta"]["node"] for x in lines if "span_id" in x}
    assert {"small", "medium", "large", "verifier", "confidence", "escalation"} <= nodes

    # The T1-PASS answer was cached: asking again is a T0 cache hit.
    resp, _ = await rt.run_with_trace(rt.new_request(CASES[0][0]))
    assert resp.tier_path == [Tier.T0] and resp.final_model == "t0:cache"
    await rt.aclose()
