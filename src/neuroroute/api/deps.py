"""Wiring factories for components other agents own (docs/11: concrete wiring lives here).

`neuroroute.runtime` (the composition root) resolves each by dotted path from
config/base/runtime.yaml `wiring` and calls it once at boot as `factory(cfg, paths)`, or
`factory(cfg, paths, shared=SharedResources(...))` when it declares `shared`. Each reads
its own YAML file from the settings' config directory (`paths.config(...)`).

- build_risk_assessor / build_tool_predictor: Agent 2's V0 detectors on the ONE shared
  ONNX encoder (SharedResources.text_encoder, loaded with the trained router). Without it
  they still build and run on rules only (degraded=True, risk floored at MEDIUM).
- build_prefetch_planner: Agent 2's argument builders behind Agent 1's PrefetchPlanner.
- build_tool_registry: Agent 2's tool catalogue (Mapping[ToolName, Tool]); web_search's
  record/replay mode comes from NEUROROUTE_CASSETTE (runtime.yaml `cassette.env_var`).
- build_signal_extractor: Agent 2's SignalExtractor; `t0` is the runtime's T0 probe
  adapter (pipeline/signals/cache.py `ReflexT0Probe`, same key/cache/templates as the
  gate). Output goes to Trace.signals only; it never influences routing.
- build_ingestor / build_vision_router: Agent 3's local ingest (behind the core-contract
  adapter) and rule-based VisionRouter.
- build_jev_router: V2 only (D-036). Called by the runtime when a request asks for V2,
  not from `wiring`, because it needs the runtime's Jev client.

Blocking work (embedding the detector examples) happens here, at boot.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import get_args

import yaml

from neuroroute.core.config import Config, JevConnection, JevRouterConfig, ResolvedPaths
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.encoder import SharedResources
from neuroroute.pipeline.estimator.heuristic import (
    NO_SHARED_ENCODER,
    HeuristicRiskAssessor,
    HeuristicToolPredictor,
    LoadedEncoder,
    RiskExamplesConfig,
    ToolExamplesConfig,
)
from neuroroute.pipeline.estimator.jev import (
    JevRiskAssessor,
    JevRouter,
    JevTierEstimator,
    JevToolPredictor,
    routing_context,
)
from neuroroute.pipeline.ingest.adapter import CoreIngestor
from neuroroute.pipeline.ingest.config import load_ingest_config
from neuroroute.pipeline.ingest.modality.audio import WhisperSpeechRecognizer
from neuroroute.pipeline.ingest.normalize import LocalIngestor
from neuroroute.pipeline.planner.prefetch import ArgumentPrefetchPlanner, PrefetchConfig
from neuroroute.pipeline.planner.vision import RuleVisionRouter, load_vision_router_config
from neuroroute.pipeline.signals.extract import SignalExtractor, SignalsConfig, T0Probe
from neuroroute.pipeline.signals.lexicon import Lexicon, LexiconConfig
from neuroroute.providers.fetch.base import load_media_fetch_config
from neuroroute.providers.fetch.http_media import HttpMediaFetcher
from neuroroute.providers.jev.base import JevClient
from neuroroute.providers.tools.base import Tool
from neuroroute.providers.tools.impls._web_cassette import CassetteMode
from neuroroute.providers.tools.registry import ToolsConfig, build_registry

LEXICON = "lexicon.yaml"
RISK_EXAMPLES = "risk_examples.yaml"
TOOL_EXAMPLES = "tool_examples.yaml"
TOOLS = "tools.yaml"
MODALITY = "modality.yaml"


def _lexicon(paths: ResolvedPaths) -> Lexicon:
    return Lexicon(LexiconConfig.from_yaml(paths.config(LEXICON)))


def _encoder(shared: SharedResources, timeout_ms: int) -> LoadedEncoder:
    enc = shared.text_encoder
    return LoadedEncoder(enc, timeout_ms, "" if enc is not None else NO_SHARED_ENCODER)


def build_risk_assessor(
    cfg: Config, paths: ResolvedPaths, shared: SharedResources
) -> HeuristicRiskAssessor:
    rcfg = RiskExamplesConfig.from_yaml(paths.config(RISK_EXAMPLES))
    return HeuristicRiskAssessor.build(
        _lexicon(paths), rcfg, _encoder(shared, rcfg.encoder.encode_timeout_ms)
    )


def build_tool_predictor(
    cfg: Config, paths: ResolvedPaths, shared: SharedResources
) -> HeuristicToolPredictor:
    # One encode timeout for both detectors: risk_examples.yaml `encoder` (shared section).
    rcfg = RiskExamplesConfig.from_yaml(paths.config(RISK_EXAMPLES))
    tcfg = ToolExamplesConfig.from_yaml(paths.config(TOOL_EXAMPLES))
    return HeuristicToolPredictor.build(
        _lexicon(paths), tcfg, _encoder(shared, rcfg.encoder.encode_timeout_ms)
    )


def _cassette_mode(cfg: Config) -> CassetteMode:
    raw = os.environ.get(cfg.runtime.cassette.env_var, "off").strip().lower()
    for m in get_args(CassetteMode):
        if raw == m:
            return m  # type: ignore[no-any-return]
    return "off"


def build_tool_registry(cfg: Config, paths: ResolvedPaths) -> Mapping[ToolName, Tool]:
    tcfg = ToolsConfig.from_yaml(paths.config(TOOLS))
    return build_registry(tcfg, paths.repo_root, cassette_mode=_cassette_mode(cfg)).tools


def build_prefetch_planner(cfg: Config, paths: ResolvedPaths) -> ArgumentPrefetchPlanner:
    return ArgumentPrefetchPlanner(PrefetchConfig.from_yaml(paths.config(TOOLS)))


def build_signal_extractor(cfg: Config, paths: ResolvedPaths, t0: T0Probe) -> SignalExtractor:
    return SignalExtractor(_lexicon(paths), SignalsConfig.from_yaml(paths.config(LEXICON)), t0=t0)


def build_ingestor(cfg: Config, paths: ResolvedPaths) -> CoreIngestor:
    path = paths.config(MODALITY)
    icfg = load_ingest_config(path)
    inner = LocalIngestor(
        icfg,
        WhisperSpeechRecognizer(icfg.asr, icfg.binaries.ffmpeg),
        HttpMediaFetcher(load_media_fetch_config(path)),
    )
    return CoreIngestor(inner, icfg)


def build_vision_router(cfg: Config, paths: ResolvedPaths) -> RuleVisionRouter:
    return RuleVisionRouter(load_vision_router_config(paths.config(MODALITY)))


JEV_ROUTER = "jev_router.yaml"


def build_jev_router(
    cfg: Config, paths: ResolvedPaths, client: JevClient, conn: JevConnection
) -> tuple[JevRiskAssessor, JevToolPredictor, JevTierEstimator]:
    """V2 (D-036): risk, tool need and tier odds, all from ONE Jev call per request."""
    rcfg = JevRouterConfig.model_validate(yaml.safe_load(paths.config(JEV_ROUTER).read_text()))
    router = JevRouter(client, rcfg, conn, routing_context(rcfg, cfg))
    return JevRiskAssessor(router), JevToolPredictor(router), JevTierEstimator(router)
