"""The "What happened" steps name who made the routing call (D-036, D-046)."""

from __future__ import annotations

from pathlib import Path

from neuroroute.api.explain import explain
from neuroroute.core.contracts.enums import RouterVersion
from tests.unit.test_orchestrator import ask, runtime


async def test_router_step_names_jev_only_in_v2(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"small": True})
    _, trace = await ask(rt)
    v1 = [s.label for s in explain(trace)]
    v2 = [s.label for s in explain(trace.model_copy(update={"version": RouterVersion.V2}))]
    assert "Router" in v1 and "Router (Jev)" not in v1
    assert "Router (Jev)" in v2 and "Router" not in v2
