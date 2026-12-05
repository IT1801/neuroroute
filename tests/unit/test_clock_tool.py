from __future__ import annotations

import pytest

from neuroroute.providers.tools.impls.clock import ClockTool
from neuroroute.providers.tools.registry import ToolsConfig
from tests.fakes_detection import CONFIG, make_ctx


@pytest.fixture
def clock() -> ClockTool:
    return ClockTool(ToolsConfig.from_yaml(CONFIG / "tools.yaml").clock)


async def test_now_uses_injected_clock(clock: ClockTool) -> None:
    res = await clock.run({"operation": "now", "timezone": "Asia/Tokyo"}, make_ctx())
    assert res.ok
    assert res.value["iso"] == "2026-12-05T18:30:00+09:00"
    assert res.value["weekday"] == "Saturday"


async def test_now_default_timezone(clock: ClockTool) -> None:
    res = await clock.run({"operation": "now"}, make_ctx())
    assert res.ok and res.value["iso"] == "2026-12-05T09:30:00+00:00"


async def test_convert(clock: ClockTool) -> None:
    args = {
        "operation": "convert",
        "datetime": "2026-12-05T15:00",
        "from_timezone": "Europe/London",
        "to_timezone": "America/New_York",
    }
    res = await clock.run(args, make_ctx())
    assert res.ok and res.value["to"]["time"] == "10:00:00"


async def test_add_from_now(clock: ClockTool) -> None:
    res = await clock.run({"operation": "add", "days": 90}, make_ctx())
    assert res.ok and res.value["result"]["date"] == "2027-03-05"


async def test_diff(clock: ClockTool) -> None:
    args = {"operation": "diff", "start": "2026-12-05", "end": "2026-12-25"}
    res = await clock.run(args, make_ctx())
    assert res.ok and res.value["days"] == 20


@pytest.mark.parametrize(
    "args",
    [
        {"operation": "now", "timezone": "Mars/Olympus"},
        {"operation": "convert", "datetime": "2026-12-05T15:00"},
        {"operation": "diff", "start": "yesterday", "end": "2026-12-25"},
        {"operation": "sleep"},
        {"operation": "add", "datetime": "9999-12-31", "days": 10},
    ],
)
async def test_failures_are_results(clock: ClockTool, args: dict[str, object]) -> None:
    res = await clock.run(args, make_ctx())
    assert not res.ok and res.error


async def test_client_hint_timezone_overrides_default(clock: ClockTool) -> None:
    ctx = make_ctx(client_hints={"timezone": "Asia/Kolkata"})
    res = await clock.run({"operation": "now"}, ctx)
    assert res.ok and res.value["iso"] == "2026-12-05T15:00:00+05:30"


async def test_explicit_timezone_beats_hint(clock: ClockTool) -> None:
    ctx = make_ctx(client_hints={"timezone": "Asia/Kolkata"})
    res = await clock.run({"operation": "now", "timezone": "UTC"}, ctx)
    assert res.ok and res.value["utc_offset"] == "+0000"


async def test_bad_hint_fails_loudly(clock: ClockTool) -> None:
    res = await clock.run({"operation": "now"}, make_ctx(client_hints={"timezone": "Nowhere"}))
    assert not res.ok and "unknown timezone" in (res.error or "")
