"""Executor-side protocols.

`Tool` is Agent 2's protocol (providers/tools/base.py, a base module the pipeline may
import, docs/11), re-exported here so executor code has one name for it. Merge note: the
structural copy Agent 1 kept here declared `cost_usd` / `timeout_ms` as ClassVars; Agent 2's
implementation reads them from config/base/tools.yaml, so they are instance properties,
plus `prefetch_safe`.

The tool catalogue the runtime passes in is a `Mapping[ToolName, Tool]` (Agent 2's
registry, providers/tools/registry.py, wired in api/deps.py). `schema` is the provider-
neutral function declaration {"name", "description", "parameters": <JSON schema>}; its
"description" is shown to the model.
"""

from __future__ import annotations

from collections.abc import Mapping

from neuroroute.core.contracts.enums import ToolName
from neuroroute.providers.tools.base import Tool

ToolCatalogue = Mapping[ToolName, Tool]

__all__ = ["Tool", "ToolCatalogue"]
