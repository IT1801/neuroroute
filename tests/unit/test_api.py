"""POST /v1/ask (D-027): one warm runtime per (mode, version), typed errors mapped to HTTP
codes. Version v2 (Jev, D-036) is 503 live without the Jev key. Replay (D-047) plays back
the recorded pilot prompts and builds T0-only runtimes for everything else."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import neuroroute.api.app as api
from neuroroute.api.explain import Step
from neuroroute.core.clock import ManualClock
from neuroroute.core.contracts.enums import RouterVersion, RunMode, Status
from neuroroute.core.contracts.trace import Response
from neuroroute.core.errors import ConfigError, ProviderError, ReplayMiss
from neuroroute.core.sink import NullSink


class FakeRuntime:
    def __init__(
        self, mode: RunMode, version: RouterVersion = RouterVersion.V1, t0_only: str | None = None
    ) -> None:
        self.mode = mode
        self.version = version
        self.t0_only = t0_only
        self.sink = NullSink()
        self.settings = SimpleNamespace(paths=SimpleNamespace(output=lambda p: f"/out/{p}"))
        self.cfg = SimpleNamespace(
            runtime=SimpleNamespace(telemetry=SimpleNamespace(spans_path="runs/live/spans.jsonl"))
        )
        self.closed = False

    def new_request(self, text: str, request_id: str | None = None) -> tuple[str, str]:
        return text, request_id or "r-generated"

    async def run_with_trace(self, req: tuple[str, str]) -> tuple[Response, Any]:
        text, rid = req
        if text == "miss":
            raise ReplayMiss("replay: no match", retryable=False)
        if text == "upstream":
            raise ProviderError("openrouter 500: boom")
        if text == "bug":
            raise ValueError("a bug")
        resp = Response(
            request_id=rid,
            text=f"answer to {text}",
            status=Status.OK,
            confidence=1.0,
            tier_path=["T0"],
            final_model="t0:template",
            final_tier="T0",
            total_ms=1.0,
            total_usd=0.0,
            total_tokens=0,
            escalations=0,
            degraded=False,
            trace_id="t1",
            mode=self.mode,
            version=self.version,
        )
        return resp, SimpleNamespace(tier_choice=None, risk=None)

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[FakeRuntime]:
    made: list[FakeRuntime] = []

    async def fake_build(
        mode: RunMode,
        version: RouterVersion = RouterVersion.V1,
        t0_only_miss: str | None = None,
    ) -> FakeRuntime:
        rt = FakeRuntime(mode, version, t0_only_miss)
        made.append(rt)
        return rt

    monkeypatch.setattr(api, "build_runtime", fake_build)
    # The fake trace is not a real Trace; the explanation is covered by the replay check.
    monkeypatch.setattr(api, "explain", lambda trace: [Step(label="Result", text="ok")])
    return made


def test_ask_reuses_one_runtime_per_mode(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        for _ in range(2):
            r = c.post("/v1/ask", json={"text": " hi ", "mode": "replay"})
            assert r.status_code == 200
            assert r.json()["response"]["text"] == "answer to hi"
            assert r.json()["steps"][0]["label"] == "Result"
        assert c.post("/v1/ask", json={"text": "hi", "mode": "live"}).status_code == 200
    assert [rt.mode for rt in built] == [RunMode.REPLAY, RunMode.LIVE]
    assert all(rt.closed for rt in built)  # closed on shutdown


def test_default_mode_is_replay(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        assert c.post("/v1/ask", json={"text": "hi"}).json()["response"]["mode"] == "replay"


def test_replay_miss_is_422_with_hint(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        r = c.post("/v1/ask", json={"text": "miss", "mode": "replay"})
    assert r.status_code == 422 and "Switch to Live" in r.json()["detail"]
    assert built[0].t0_only == "not in the replay set"  # replay runtimes stop after T0


def test_empty_text_rejected(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        assert c.post("/v1/ask", json={"text": ""}).status_code == 422


def test_version_defaults_to_v1_and_v2_gets_its_own_runtime(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        r1 = c.post("/v1/ask", json={"text": "hi", "mode": "live"})
        r2 = c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
        c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
    assert r1.json()["response"]["version"] == "v1"
    assert r2.json()["response"]["version"] == "v2"
    assert [(rt.mode, rt.version) for rt in built] == [
        (RunMode.LIVE, RouterVersion.V1),
        (RunMode.LIVE, RouterVersion.V2),
    ]


RECORDED = "Who won the oscar over wolf of wall street?"


def test_replay_plays_back_each_versions_recording(
    built: list[FakeRuntime], monkeypatch: pytest.MonkeyPatch
) -> None:
    played = api.play

    async def instant(*args: Any) -> Any:
        return await played(*args[:4], 0.0)  # time_scale 0: no real waiting

    monkeypatch.setattr(api, "play", instant)
    with TestClient(api.create_app(warm=False)) as c:
        out = {
            v: c.post(
                "/v1/ask",
                json={"text": f"  {RECORDED} ", "version": v},
                headers={"X-Request-ID": f"rq-{v}"},
            ).json()
            for v in ("v1", "v2")
        }
        prompts = c.get("/v1/replay/prompts").json()
    for v, body in out.items():
        assert body["response"]["version"] == v and body["response"]["mode"] == "replay"
        assert body["response"]["request_id"] == f"rq-{v}"
        assert body["grade"]["item_id"].startswith("nq") and body["grade"]["run_id"]
    assert out["v1"]["grade"]["run_id"] != out["v2"]["grade"]["run_id"]  # V2 = strict run
    assert len(prompts) == 40 and {p["source"] for p in prompts} == {
        "gsm8k",
        "arc_challenge",
        "truthfulqa",
        "nq_open",
    }


def test_v2_without_jev_key_is_503_and_v1_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_build(
        mode: RunMode, version: RouterVersion = RouterVersion.V1, t0_only_miss: str | None = None
    ) -> FakeRuntime:
        if version is RouterVersion.V2:
            raise ConfigError("V2 needs the Jev key: set one of ['JEV_API_KEY'] (env or .env)")
        return FakeRuntime(mode, version)

    monkeypatch.setattr(api, "build_runtime", fake_build)
    monkeypatch.setattr(api, "explain", lambda trace: [Step(label="Result", text="ok")])
    with TestClient(api.create_app(warm=False)) as c:
        r = c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
        assert r.status_code == 503 and "Jev key" in r.json()["detail"]
        assert c.post("/v1/ask", json={"text": "hi", "mode": "live"}).status_code == 200


# --------------------------------------------------------------------- D-041 operations


def test_request_id_is_echoed_or_generated_and_reaches_the_pipeline(
    built: list[FakeRuntime],
) -> None:
    with TestClient(api.create_app(warm=False)) as c:
        r = c.post("/v1/ask", json={"text": "hi"}, headers={"X-Request-ID": "abc-123"})
        assert r.headers["x-request-id"] == "abc-123"
        assert r.json()["response"]["request_id"] == "abc-123"
        g = c.post("/v1/ask", json={"text": "hi"})
        assert g.headers["x-request-id"].startswith("r_")
        assert g.json()["response"]["request_id"] == g.headers["x-request-id"]
        bad = c.post("/v1/ask", json={"text": "hi"}, headers={"X-Request-ID": "x" * 65})
        assert bad.headers["x-request-id"].startswith("r_")  # invalid ids are replaced


def test_errors_are_json_with_code_and_request_id(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app(warm=False), raise_server_exceptions=False) as c:
        miss = c.post("/v1/ask", json={"text": "miss"}, headers={"X-Request-ID": "m1"})
        assert miss.status_code == 422
        assert miss.json()["code"] == "replay_miss" and miss.json()["request_id"] == "m1"
        up = c.post("/v1/ask", json={"text": "upstream"})
        assert up.status_code == 502 and up.json()["code"] == "upstream_error"
        empty = c.post("/v1/ask", json={"text": ""})
        assert empty.json()["code"] == "invalid_request"
        assert empty.json()["detail"].startswith("invalid request: text")
        bug = c.post("/v1/ask", json={"text": "bug"})
        assert bug.status_code == 500 and bug.json()["code"] == "internal_error"
        assert "a bug" not in bug.json()["detail"]  # no internals leak to the caller
        assert bug.headers["x-request-id"] == bug.json()["request_id"]
        assert c.get("/v1/nope").json()["code"] == "not_found"


def test_ready_after_warm_up_and_health_always_ok(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        assert c.get("/v1/health").json() == {"status": "ok"}
        for _ in range(50):
            r = c.get("/v1/ready")
            if r.status_code == 200:
                break
        assert r.json() == {"status": "ready"}
    assert [(rt.mode, rt.version) for rt in built] == [(RunMode.REPLAY, RouterVersion.V1)]
    assert all(rt.closed for rt in built)  # closed on shutdown


def test_ready_is_503_when_warm_up_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(
        mode: RunMode, version: RouterVersion = RouterVersion.V1, t0_only_miss: str | None = None
    ) -> FakeRuntime:
        raise ConfigError("router artifact not found")

    monkeypatch.setattr(api, "build_runtime", broken)
    with TestClient(api.create_app()) as c:
        for _ in range(50):
            r = c.get("/v1/ready")
            if r.json()["status"] != "starting":
                break
        assert r.status_code == 503 and r.json()["status"] == "failed"
        assert "router artifact" in r.json()["detail"]
        assert c.get("/v1/health").status_code == 200  # alive, just not ready


def test_rate_limit_windows_follow_the_injected_clock() -> None:
    clock = ManualClock()
    lim = api._RateLimit({"per_minute": 2, "per_day": 3}, clock)
    assert lim.take() is None and lim.take() is None
    assert lim.take() == "live limit reached (2 per minute)"
    clock.advance(61_000)
    assert lim.take() is None
    assert lim.take() == "live limit reached (3 per day)"
    clock.advance(86_400_001)
    assert lim.take() is None


async def test_drain_waits_for_in_flight_requests() -> None:
    life = api._Lifecycle()
    life.enter()
    waiter = asyncio.create_task(life.idle.wait())
    await asyncio.sleep(0)
    assert not waiter.done()
    life.leave()
    await asyncio.wait_for(waiter, 1)
