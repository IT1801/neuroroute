from __future__ import annotations

from neuroroute.providers.tools.impls.web_search import WebHit, WebSearchTool
from neuroroute.providers.tools.registry import ToolsConfig
from tests.fakes_detection import CONFIG, FakeWebBackend, make_ctx

CFG = ToolsConfig.from_yaml(CONFIG / "tools.yaml").web_search


def _hits(n: int) -> list[WebHit]:
    return [WebHit(title=f"t{i}", url=f"https://x/{i}", snippet="s" * 1000) for i in range(n)]


def test_config_order_is_duckduckgo_then_auto() -> None:
    assert CFG.backends == ["duckduckgo", "auto"]


async def test_duckduckgo_answers_first() -> None:
    backend = FakeWebBackend(hits=_hits(20))
    ctx = make_ctx()
    res = await WebSearchTool(CFG, backend).run({"query": "latest news"}, ctx)
    assert res.ok
    assert res.value["backend"] == "duckduckgo" and res.value["fallback_errors"] == []
    assert len(res.value["results"]) == CFG.max_results
    assert len(res.value["results"][0]["snippet"]) == CFG.snippet_max_chars
    assert backend.calls == [("duckduckgo", "latest news")]
    assert ctx.spans[-1].meta["backend"] == "duckduckgo"


async def test_falls_back_to_auto_when_duckduckgo_errors() -> None:
    backend = FakeWebBackend(per_backend={"duckduckgo": "search failed: blocked", "auto": _hits(2)})
    ctx = make_ctx()
    res = await WebSearchTool(CFG, backend).run({"query": "q"}, ctx)
    assert res.ok and res.value["backend"] == "auto"
    assert res.value["fallback_errors"] == ["duckduckgo: search failed: blocked"]
    assert [b for b, _ in backend.calls] == ["duckduckgo", "auto"]
    assert ctx.spans[-1].meta["backend"] == "auto"
    assert ctx.spans[-1].meta["fallback_errors"] == res.value["fallback_errors"]


async def test_falls_back_when_duckduckgo_returns_nothing() -> None:
    backend = FakeWebBackend(per_backend={"duckduckgo": [], "auto": _hits(1)})
    res = await WebSearchTool(CFG, backend).run({"query": "q"}, make_ctx())
    assert res.ok and res.value["backend"] == "auto"
    assert res.value["fallback_errors"] == ["duckduckgo: no results"]


async def test_all_backends_fail_is_result() -> None:
    backend = FakeWebBackend(error="rate limited by search provider: 202")
    ctx = make_ctx()
    res = await WebSearchTool(CFG, backend).run({"query": "q"}, ctx)
    assert not res.ok and "all search backends failed" in (res.error or "")
    assert "duckduckgo: rate limited" in (res.error or "") and "auto: rate limited" in (
        res.error or ""
    )
    assert ctx.spans[-1].ok is False and ctx.spans[-1].meta["tool"] == "web_search"


async def test_timeout_is_result() -> None:
    cfg = CFG.model_copy(update={"timeout_ms": 50})
    res = await WebSearchTool(cfg, FakeWebBackend(delay_s=0.5)).run({"query": "q"}, make_ctx())
    assert not res.ok and "timed out" in (res.error or "")
    assert res.latency_ms < 400


async def test_deadline_bounds_timeout() -> None:
    backend = FakeWebBackend(delay_s=0.5)
    res = await WebSearchTool(CFG, backend).run({"query": "q"}, make_ctx(deadline_in_s=0.05))
    assert not res.ok and "timed out" in (res.error or "")
