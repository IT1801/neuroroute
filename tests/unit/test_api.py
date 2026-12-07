"""POST /v1/ask (D-027): one warm runtime per (mode, version), typed errors mapped to HTTP
codes. Version v2 (Jev, D-036) is live-only and 503 without the Jev key."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import neuroroute.api.app as api
from neuroroute.api.explain import Step
from neuroroute.core.contracts.enums import RouterVersion, RunMode, Status
from neuroroute.core.contracts.trace import Response
from neuroroute.core.errors import ConfigError, ReplayMiss


class FakeRuntime:
    def __init__(self, mode: RunMode, version: RouterVersion = RouterVersion.V1) -> None:
        self.mode = mode
        self.version = version
        self.settings = SimpleNamespace(paths=SimpleNamespace(output=lambda p: f"/out/{p}"))
        self.cfg = SimpleNamespace(
            runtime=SimpleNamespace(telemetry=SimpleNamespace(spans_path="runs/live/spans.jsonl"))
        )
        self.closed = False

    def new_request(self, text: str) -> str:
        return text

    async def run_with_trace(self, text: str) -> tuple[Response, Any]:
        if text == "miss":
            raise ReplayMiss("replay: no match", retryable=False)
        resp = Response(
            request_id="r1",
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

    async def fake_build(mode: RunMode, version: RouterVersion = RouterVersion.V1) -> FakeRuntime:
        rt = FakeRuntime(mode, version)
        made.append(rt)
        return rt

    monkeypatch.setattr(api, "build_runtime", fake_build)
    # The fake trace is not a real Trace; the explanation is covered by the replay check.
    monkeypatch.setattr(api, "explain", lambda trace: [Step(label="Result", text="ok")])
    return made


def test_ask_reuses_one_runtime_per_mode(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        for _ in range(2):
            r = c.post("/v1/ask", json={"text": " hi ", "mode": "replay"})
            assert r.status_code == 200
            assert r.json()["response"]["text"] == "answer to hi"
            assert r.json()["steps"][0]["label"] == "Result"
        assert c.post("/v1/ask", json={"text": "hi", "mode": "live"}).status_code == 200
    assert [rt.mode for rt in built] == [RunMode.REPLAY, RunMode.LIVE]
    assert all(rt.closed for rt in built)  # closed on shutdown


def test_default_mode_is_replay(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        assert c.post("/v1/ask", json={"text": "hi"}).json()["response"]["mode"] == "replay"


def test_replay_miss_is_422_with_hint(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        r = c.post("/v1/ask", json={"text": "miss", "mode": "replay"})
    assert r.status_code == 422 and "Switch to live" in r.json()["detail"]


def test_empty_text_rejected(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        assert c.post("/v1/ask", json={"text": ""}).status_code == 422


def test_version_defaults_to_v1_and_v2_gets_its_own_runtime(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        r1 = c.post("/v1/ask", json={"text": "hi", "mode": "live"})
        r2 = c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
        c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
    assert r1.json()["response"]["version"] == "v1"
    assert r2.json()["response"]["version"] == "v2"
    assert [(rt.mode, rt.version) for rt in built] == [
        (RunMode.LIVE, RouterVersion.V1),
        (RunMode.LIVE, RouterVersion.V2),
    ]


def test_v2_is_live_only(built: list[FakeRuntime]) -> None:
    with TestClient(api.create_app()) as c:
        r = c.post("/v1/ask", json={"text": "hi", "mode": "replay", "version": "v2"})
    assert r.status_code == 400 and "live mode only" in r.json()["detail"]
    assert built == []  # rejected before any runtime is built


def test_v2_without_jev_key_is_503_and_v1_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_build(mode: RunMode, version: RouterVersion = RouterVersion.V1) -> FakeRuntime:
        if version is RouterVersion.V2:
            raise ConfigError("V2 needs the Jev key: set one of ['JEV_API_KEY'] (env or .env)")
        return FakeRuntime(mode, version)

    monkeypatch.setattr(api, "build_runtime", fake_build)
    monkeypatch.setattr(api, "explain", lambda trace: [Step(label="Result", text="ok")])
    with TestClient(api.create_app()) as c:
        r = c.post("/v1/ask", json={"text": "hi", "mode": "live", "version": "v2"})
        assert r.status_code == 503 and "Jev key" in r.json()["detail"]
        assert c.post("/v1/ask", json={"text": "hi", "mode": "live"}).status_code == 200
