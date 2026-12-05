from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.core.errors import ToolFailure
from neuroroute.providers.tools.impls._web_cassette import CassetteWebBackend
from neuroroute.providers.tools.impls.web_search import WebHit
from neuroroute.providers.tools.registry import ToolsConfig, build_registry
from tests.fakes_detection import CONFIG, ROOT, FakeWebBackend, make_ctx

HITS = [WebHit(title="t", url="https://example.com", snippet="s")]


def _wrap(inner: FakeWebBackend, d: Path, mode: str) -> CassetteWebBackend:
    return CassetteWebBackend(inner, d, mode, "us-en", "moderate")  # type: ignore[arg-type]


def test_record_then_replay(tmp_path: Path) -> None:
    live = FakeWebBackend(hits=HITS)
    assert _wrap(live, tmp_path, "record").search("q", 5, 1.0, "duckduckgo") == HITS
    assert len(list(tmp_path.glob("*.json"))) == 1
    offline = FakeWebBackend(error="must not be called")
    assert _wrap(offline, tmp_path, "replay").search("q", 5, 1.0, "duckduckgo") == HITS
    assert offline.calls == []


def test_replay_miss_is_tool_failure(tmp_path: Path) -> None:
    with pytest.raises(ToolFailure, match="cassette miss"):
        _wrap(FakeWebBackend(hits=HITS), tmp_path, "replay").search("q", 5, 1.0, "auto")


def test_key_depends_on_params(tmp_path: Path) -> None:
    rec = _wrap(FakeWebBackend(hits=HITS), tmp_path, "record")
    rec.search("q", 5, 1.0, "duckduckgo")
    rec.search("q", 5, 1.0, "auto")
    rec.search("q", 3, 1.0, "auto")
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_failures_are_not_recorded(tmp_path: Path) -> None:
    with pytest.raises(ToolFailure):
        _wrap(FakeWebBackend(error="blocked"), tmp_path, "record").search("q", 5, 1.0, "auto")
    assert list(tmp_path.glob("*.json")) == []


async def test_replay_reproduces_fallback_through_the_tool(tmp_path: Path) -> None:
    cfg = ToolsConfig.from_yaml(CONFIG / "tools.yaml")
    cfg = cfg.model_copy(
        update={"web_search": cfg.web_search.model_copy(update={"cassette_dir": str(tmp_path)})}
    )
    live = FakeWebBackend(per_backend={"duckduckgo": "blocked", "auto": HITS})
    rec = build_registry(cfg, ROOT, web_backend=live, cassette_mode="record")
    first = await rec.tools["web_search"].run({"query": "q"}, make_ctx())  # type: ignore[index]
    rep = build_registry(cfg, ROOT, web_backend=FakeWebBackend(error="x"), cassette_mode="replay")
    again = await rep.tools["web_search"].run({"query": "q"}, make_ctx())  # type: ignore[index]
    assert first.ok and again.ok
    assert again.value["backend"] == "auto" and again.value["results"] == first.value["results"]
