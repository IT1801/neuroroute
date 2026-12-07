"""Typed benchmark config (config/environments/bench.yaml). Malformed YAML fails at load."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "environments" / "bench.yaml"


class Mode(StrEnum):
    REPLAY = "replay"
    LIVE = "live"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataCfg(_Strict):
    root: Path | None
    labels_path: Path
    eval_parquet_glob: str
    split: str
    exclude_near_dups: bool
    near_dup_dir: Path


class SampleCfg(_Strict):
    n: int
    seed: int
    method: Literal["stratified_source", "uniform"]
    min_per_source: int


class QualityCfg(_Strict):
    pass_threshold: float


class StatsCfg(_Strict):
    bootstrap_resamples: int
    bootstrap_seed: int
    ci_level: float


class RandomRouterCfg(_Strict):
    seed: int
    match_on: Literal["final_tier", "first_tier"]
    t0_maps_to: str


class PipelineCfg(_Strict):
    factory: str | None
    concurrency: int
    timeout_s: float


class LiveCfg(_Strict):
    base_url: str
    api_key_env: list[str]
    max_usd: float
    answer_max_tokens: int
    timeout_s: float
    concurrency: int
    max_retries: int
    rate_limit_wait_s: float
    chars_per_token_est: float
    cache_dir: Path
    # D-037: per-prompt spend estimate for items with no SPROUT token counts (the public
    # eval set), by policy, plus "judge" per judged answer. Measured on the D-032 run.
    per_prompt_usd_est: dict[str, float] = {}


class JudgeCfg(_Strict):
    model: str
    prompt_path: Path
    max_tokens: int
    empty_retries: int
    price_in_per_mtok: float
    price_out_per_mtok: float
    out_tokens_est: int


class SpotcheckCfg(_Strict):
    n: int
    seed: int


class OutputCfg(_Strict):
    runs_dir: Path


class BenchConfig(_Strict):
    run_name: str
    data: DataCfg
    sample: SampleCfg
    tiers: list[str]
    models_config: Path
    quality: QualityCfg
    stats: StatsCfg
    random_router: RandomRouterCfg
    pipeline: PipelineCfg
    live: LiveCfg
    judge: JudgeCfg
    spotcheck: SpotcheckCfg
    output: OutputCfg

    def repo_path(self, p: Path) -> Path:
        """Resolve a path the harness owns (config, prompts, outputs) against this repo."""
        return p if p.is_absolute() else REPO_ROOT / p

    def data_path(self, p: Path) -> Path:
        """Resolve a read-only data path against `data.root` (default: this repo)."""
        if p.is_absolute():
            return p
        return (self.data.root or REPO_ROOT) / p


class LatencyModel(BaseModel):
    """models.yaml role `latency`: the ESTIMATED replay latency (single source of truth,
    user decision 2026-12-05; the pipeline's replay client reads the same numbers)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    ttft_ms: float
    output_tokens_per_s: float


class RoleCfg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str
    family: str
    sprout_column: str
    price_in_per_mtok: float
    price_out_per_mtok: float
    latency: LatencyModel


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    provider: str
    roles: dict[str, RoleCfg]
    tiers: dict[str, str]

    def tier_role(self, tier: str) -> RoleCfg:
        return self.roles[self.tiers[tier]]

    def usd(self, role: str, tokens_in: float, tokens_out: float) -> float:
        r = self.roles[role]
        return (tokens_in * r.price_in_per_mtok + tokens_out * r.price_out_per_mtok) / 1e6


def load_config(path: Path = DEFAULT_CONFIG, data_root: Path | None = None) -> BenchConfig:
    cfg = BenchConfig.model_validate(yaml.safe_load(path.read_text())["bench"])
    if data_root is not None:
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"root": data_root})})
    return cfg


def load_models(cfg: BenchConfig) -> ModelsConfig:
    raw = yaml.safe_load(cfg.repo_path(cfg.models_config).read_text())
    return ModelsConfig.model_validate(raw)
