"""Tool registry: name → Tool, built from config/base/tools.yaml.

Concrete wiring belongs in api/deps.py (docs/11): it calls `build_registry` once at boot
and hands the registry (or its `tools` mapping) to the planner and executor. Pipeline code
must not import this module or the impls; it takes a `Mapping[ToolName, Tool]`.

Only tools with `enabled: true` are registered. `http_get` and `code_exec` (docs/03) are
not built yet and have no config entry.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict

from neuroroute.core.contracts.enums import ToolName
from neuroroute.providers.tools.base import Tool, load_yaml
from neuroroute.providers.tools.impls._web_cassette import CassetteMode, CassetteWebBackend
from neuroroute.providers.tools.impls.calculator import CalculatorConfig, CalculatorTool
from neuroroute.providers.tools.impls.clock import ClockConfig, ClockTool
from neuroroute.providers.tools.impls.doc_search import DocSearchConfig, DocSearchTool
from neuroroute.providers.tools.impls.web_search import (
    DdgsBackend,
    WebSearchBackend,
    WebSearchConfig,
    WebSearchTool,
)


class ToolsConfig(BaseModel):
    """The `tools:` section of config/base/tools.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calculator: CalculatorConfig
    clock: ClockConfig
    doc_search: DocSearchConfig
    web_search: WebSearchConfig

    @classmethod
    def from_yaml(cls, path: Path) -> ToolsConfig:
        return cls.model_validate(load_yaml(path)["tools"])


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        by_name: dict[ToolName, Tool] = {}
        for t in tools:
            if t.name in by_name:
                raise ValueError(f"tool {t.name} registered twice")
            by_name[t.name] = t
        self._tools = MappingProxyType(by_name)

    @property
    def tools(self) -> Mapping[ToolName, Tool]:
        return self._tools

    def get(self, name: ToolName) -> Tool | None:
        return self._tools.get(name)

    def function_schemas(self, names: list[ToolName] | None = None) -> list[dict[str, Any]]:
        """Provider-neutral function declarations: {"name", "description", "parameters"}.

        OpenAI-style APIs wrap each as {"type": "function", "function": schema}; that
        adaptation belongs to the model client.
        """
        chosen = self._tools if names is None else {n: self._tools[n] for n in names}
        return [dict(t.schema) for t in chosen.values()]


def build_registry(
    cfg: ToolsConfig,
    root: Path,
    web_backend: WebSearchBackend | None = None,
    cassette_mode: CassetteMode = "off",
) -> ToolRegistry:
    """Instantiate every enabled tool. `root` resolves relative paths (corpus, cassettes).

    `cassette_mode` comes from NEUROROUTE_CASSETTE (read by the caller); web_search is
    wrapped in its record/replay backend unless it is "off".
    """
    tools: list[Tool] = []
    if cfg.calculator.enabled:
        tools.append(CalculatorTool(cfg.calculator))
    if cfg.clock.enabled:
        tools.append(ClockTool(cfg.clock))
    if cfg.doc_search.enabled:
        tools.append(DocSearchTool(cfg.doc_search, root))
    if cfg.web_search.enabled:
        ws = cfg.web_search
        backend = web_backend if web_backend is not None else DdgsBackend(ws)
        if cassette_mode != "off":
            cdir = Path(ws.cassette_dir)
            cdir = cdir if cdir.is_absolute() else root / cdir
            backend = CassetteWebBackend(backend, cdir, cassette_mode, ws.region, ws.safesearch)
        tools.append(WebSearchTool(ws, backend))
    return ToolRegistry(tools)
