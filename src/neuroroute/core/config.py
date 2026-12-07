"""Validated configuration models (docs/06 Rule 3). Loaded by `neuroroute.settings`.

Lives in core/ so Context can carry it without core importing anything outside core.
Every model forbids unknown keys, so a typo fails at boot, not mid-request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroroute.core.contracts.enums import Risk, RunMode, Tier, ToolName


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- models.yaml


class LatencyModel(_Strict):
    """Replay latency estimate: ttft_ms + output_tokens / output_tokens_per_s."""

    ttft_ms: float
    output_tokens_per_s: float

    def estimate_ms(self, tokens_out: int) -> float:
        return self.ttft_ms + tokens_out / self.output_tokens_per_s * 1e3


class RoleConfig(BaseModel):
    # Not strict: training/settings.py reads the same file with its own schema.
    model_config = ConfigDict(frozen=True)

    model: str
    family: str
    sprout_column: str | None = None
    price_in_per_mtok: float
    price_out_per_mtok: float
    logprobs: bool
    timeout_ms: int
    latency: LatencyModel


class VerificationConfig(_Strict):
    by_generator_role: dict[str, str]  # generator role -> verifier role
    vision_role: str
    max_tokens: int
    temperature: float
    unparseable_is_fail: bool
    system_prompt: str
    user_template: str  # {question}, {answer}


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    roles: dict[str, RoleConfig]
    extra_roles: dict[str, RoleConfig] = Field(default_factory=dict)
    tiers: dict[str, str]
    verification: VerificationConfig

    def role(self, name: str) -> RoleConfig:
        if name in self.roles:
            return self.roles[name]
        return self.extra_roles[name]

    def all_roles(self) -> dict[str, RoleConfig]:
        return {**self.roles, **self.extra_roles}

    @model_validator(mode="after")
    def _check(self) -> ModelsConfig:
        names = set(self.roles) | set(self.extra_roles)
        refs = (
            set(self.tiers.values())
            | set(self.verification.by_generator_role.values())
            | set(self.verification.by_generator_role)
            | {self.verification.vision_role}
        )
        missing = refs - names
        if missing:
            raise ValueError(f"models.yaml references unknown roles: {sorted(missing)}")
        for gen, ver in self.verification.by_generator_role.items():
            if self.role(gen).family == self.role(ver).family:
                raise ValueError(f"verifier {ver} has the same family as generator {gen} (D-008)")
        return self


# --------------------------------------------------------------------------- tiers.yaml


class TemplateIntent(_Strict):
    intent: str
    phrases: list[str]
    reply: str


class NormaliseConfig(_Strict):
    unicode_form: Literal["NFC", "NFKC", "NFD", "NFKD"]
    casefold: bool
    collapse_whitespace: bool
    strip_chars: str


class CacheConfig(_Strict):
    enabled: bool
    path_template: str  # "{mode}" is replaced by live/replay
    text_only: bool


class T0Config(_Strict):
    templates: list[TemplateIntent]
    cache: CacheConfig
    normalise: NormaliseConfig


class TierToolsConfig(_Strict):
    prefetch: bool
    offer_native: bool
    # D-032: offer native tool calling only when the estimator predicted a tool.
    offer_only_when_predicted: bool
    max_rounds: int


class GenerationConfig(_Strict):
    max_tokens: int
    temperature: float
    top_logprobs: int


class TierBudgetConfig(_Strict):
    max_ms: float
    max_usd: float
    max_tokens: int


class TierConfig(_Strict):
    role: str
    graph_node: str
    vision_graph_node: str | None = None
    tools: TierToolsConfig
    generation: GenerationConfig
    budget: TierBudgetConfig
    max_escalations: int


class PlanEstimateConfig(_Strict):
    tokens_in: int
    tokens_out: int
    tool_ms: float


class PromptTemplates(_Strict):
    tool_results_header: str
    tool_result_line: str
    tool_failed_line: str
    extracted_text_block: str
    carry_forward: bool
    carry_forward_block: str


class AlertsConfig(_Strict):
    """User-facing alerts on the Response when the final verifier check did not pass (D-034)."""

    low_confidence: str  # {reason}
    low_confidence_no_reason: str
    no_answer: str


class TiersConfig(_Strict):
    t0: T0Config
    tiers: dict[str, TierConfig]
    enforce_latency_budget: bool
    request_deadline_ms: float
    # FAIL at the top tier: "flag" returns the answer as Status.UNVERIFIED (D-032);
    # "abstain" is the D-010 behaviour (Status.LOW_CONFIDENCE).
    top_tier_fail: Literal["flag", "abstain"]
    alerts: AlertsConfig
    plan_estimate: PlanEstimateConfig
    prompts: PromptTemplates

    def tier(self, t: Tier) -> TierConfig:
        return self.tiers[t.name]


# --------------------------------------------------------------------------- thresholds.yaml


class RouterKnobSource(_Strict):
    run_id: str
    target: str


class RouterKnob(_Strict):
    a: float  # T1 if P(T1 good) >= a
    b: float  # else T2 if P(T2 good) >= b, else T3


class PlannerThresholds(_Strict):
    risk_to_t3: list[Risk]
    tool_probability_threshold: float
    # False (D-026): a predicted tool is prefetched but the router picks the tier.
    # True: the pre-D-026 rule 3, a predicted tool forces T2 + tools.
    tools_force_t2: bool
    router_knob_source: RouterKnobSource
    # Set in YAML to override the knob from router_knob_source (D-026: re-tuned on live grades).
    router_knob_override: RouterKnob | None = None
    # Resolved at boot from runs/<run_id>/report.json (settings.py); not set in YAML.
    router_knob: RouterKnob | None = None


class ReplayVerifierConfig(_Strict):
    sufficient_score: float


class ThresholdsConfig(_Strict):
    planner: PlannerThresholds
    replay_verifier: ReplayVerifierConfig


# --------------------------------------------------------------------------- Jev (V2, D-036)
# Not part of `Config`: V2 is built only when a request asks for it, so a missing or broken
# Jev file never stops V1. Loaded by neuroroute.runtime from the config directory.


class JevConnection(_Strict):
    """jev.yaml: how to reach TypeSafe's System One API."""

    base_url: str
    base_url_env: str  # wins over base_url when set
    api_key_env: list[str]
    dotenv_file: str  # relative to output_root / data_root, like OpenRouter's
    connect_timeout_ms: float
    warmup_url: str  # opened once when V2 starts, so requests reuse a live connection
    keepalive_s: float
    price_in_per_mtok: float  # TypeSafe bills input tokens only


class JevQuestion(_Strict):
    type: Literal["choice"]
    instructions: str
    criteria: dict[str, str]


class JevRouterPipeline(_Strict):
    """jev_router.yaml `pipeline`: how V2 turns Jev's answers into a route."""

    timeout_ms: float
    risk_t3_probability: float  # P(high) + P(critical) at or above this -> risk HIGH -> T3
    tool_probability_threshold: float
    knob_a: float  # T1 if P(trivial) + P(simple) >= a
    knob_b: float  # T2 if P(trivial..moderate) >= b, else T3
    knob_source: str  # the run the knob was chosen in (calibration split)
    answer_cache_path_template: str  # {mode}; separate from V1's cache (user decision)


class JevRouterConfig(_Strict):
    model: str
    # Offline evaluation only (training/jev/jev_router_eval.py): the pipeline uses `pipeline`.
    timeout_s: float
    max_retries: int
    concurrency: int
    routing_context: str  # {T1_model}, {T1_in}, {T1_out}, ... filled from models.yaml
    questions: dict[str, JevQuestion]
    pipeline: JevRouterPipeline


class JevVerifierPipeline(_Strict):
    timeout_ms: float
    rule: Literal["product", "min", "correct_only"]
    pass_threshold: float  # PASS iff the combined P(yes) >= this
    threshold_source: str


class JevVerifierConfig(_Strict):
    model: str
    timeout_s: float
    max_retries: int
    concurrency: int
    questions: dict[str, JevQuestion]
    pipeline: JevVerifierPipeline


# --------------------------------------------------------------------------- runtime.yaml


class PathsConfig(_Strict):
    data_root: str  # read-only data: SPROUT parquets, router artifacts, run reports
    output_root: str  # where spans, traces and the answer cache are written


class TelemetryConfig(_Strict):
    spans_path: str  # relative to output_root
    log_level: str


class OpenRouterConfig(_Strict):
    base_url: str
    api_key_env: list[str]
    dotenv_file: str  # relative to output_root
    connect_timeout_ms: float
    # Only when a reply has no token usage: tokens ~= characters / this (flagged as estimated).
    usage_estimate_chars_per_token: float = Field(gt=0)


class RetryConfig(_Strict):
    max_retries: int
    base_backoff_ms: float
    max_backoff_ms: float


class CassetteConfig(_Strict):
    dir: str  # relative to output_root
    env_var: str


class ReplayConfig(_Strict):
    sprout_dir: str  # relative to data_root
    file_glob: str
    match_strip_outer_whitespace: bool
    run_tools: list[ToolName]  # free local tools still run in replay (shown in the trace)
    # Stored output tokens counted for cost and ESTIMATED latency are capped here, the same
    # cap the benchmark baselines use (bench.yaml live.answer_max_tokens).
    max_output_tokens: int = Field(gt=0)


class EstimatorConfig(_Strict):
    """The trained router, served from the neutral artifact (training/export/export_router.py)."""

    run_id: str  # the source run; must match router.json `source_run_id`
    router_dir: str  # artifact directory, relative to data_root; env NEUROROUTE_ROUTER_DIR wins
    threads: int = Field(ge=1)  # onnxruntime intra-op + LightGBM predict threads per request
    timeout_ms: float
    warm_up: bool


class WiringConfig(_Strict):
    """Dotted paths "pkg.module:factory" resolved by the composition root. null = not wired."""

    tier_estimator: str | None
    risk_assessor: str | None
    tool_predictor: str | None
    prefetch_planner: str | None
    tool_registry: str | None
    vision_router: str | None
    ingestor: str | None
    signal_extractor: str | None = None
    # V2 only (D-036): factory(cfg, paths, client, conn) -> (risk, tools, tier) over Jev.
    jev_router: str | None = None


class RuntimeConfig(_Strict):
    mode_default: RunMode
    paths: PathsConfig
    telemetry: TelemetryConfig
    openrouter: OpenRouterConfig
    retry: RetryConfig
    cassette: CassetteConfig
    replay: ReplayConfig
    estimator: EstimatorConfig
    wiring: WiringConfig


# --------------------------------------------------------------------------- all


class Config(_Strict):
    models: ModelsConfig
    tiers: TiersConfig
    thresholds: ThresholdsConfig
    runtime: RuntimeConfig

    @model_validator(mode="after")
    def _check(self) -> Config:
        for name, t in self.tiers.tiers.items():
            if name not in Tier.__members__ or name == "T0":
                raise ValueError(f"tiers.yaml: unknown tier {name!r}")
            self.models.role(t.role)
        return self


class ResolvedPaths(_Strict):
    """Absolute roots, resolved once at boot (settings.py). Factories receive these."""

    repo_root: Path  # where config/ and training/ code live
    data_root: Path  # read-only data (SPROUT, router artifacts, run reports)
    output_root: Path  # writable: spans, traces, answer cache
    # The config directory the settings were loaded from (NEUROROUTE_CONFIG_DIR or
    # config/base). Wired factories read their own YAML files from here (merge addition).
    config_dir: Path | None = None

    def config(self, name: str) -> Path:
        """A config file next to models.yaml / tiers.yaml, e.g. config("tools.yaml")."""
        return (self.config_dir or self.repo_root / "config" / "base") / name

    def data(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.data_root / p

    def output(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.output_root / p

    def repo(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.repo_root / p
