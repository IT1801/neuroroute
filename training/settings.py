"""Typed, validated training config. A malformed YAML fails here, not mid-run."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "training" / "configs" / "sprout_tier.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataCfg(_Strict):
    hf_dataset: str
    cache_dir: Path
    split_map: dict[str, str]
    labels_path: Path


class LabelsCfg(_Strict):
    models_config: Path
    sufficient_score: float
    unsolved_label: str
    tiers: list[str]
    peers: dict[str, list[str]]
    peer_self_weight: float
    difficulty_models: list[str]


class ReplacePattern(_Strict):
    pattern: str
    repl: str


class CleaningCfg(_Strict):
    strip_prefixes: list[str]
    question_first_marker: str
    question_first_min_chars: int
    replace_patterns: list[ReplacePattern]
    max_chars: int
    drop_unsolved: bool
    partial_credit_band: tuple[float, float]


class DedupeCfg(_Strict):
    near_dup_cosine: float
    chunk_rows: int


class EncoderCfg(_Strict):
    name: str
    max_seq_length: int
    routing_max_seq_length: int
    batch_size: int
    device: str
    embeddings_dir: Path


class LogregCfg(_Strict):
    max_iter: int
    C: float
    class_weight: str | None


class LgbmCfg(_Strict):
    run_name: str
    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    feature_fraction: float
    bagging_fraction: float
    bagging_freq: int
    lambda_l2: float
    early_stopping_rounds: int
    early_stopping_fraction: float
    latency_samples: int
    latency_budget_p95_ms: float
    # Per-head overrides of the tunable values above (training/experiments/tune_lgbm.py).
    head_params: dict[str, dict[str, float]]
    n_seeds: int
    # D-022: append nearest-neighbour outcome features (training/features/knn.py).
    use_knn: bool


class LgbmTuneCfg(_Strict):
    run_name: str
    select_on: list[str]
    grid: dict[str, list[float]]
    seed_counts: list[int]
    seed_auc_tolerance: float


class OnnxRouterCfg(_Strict):
    run_name: str
    export_dir: Path
    opset: int
    seq_lengths: list[int]
    precisions: list[str]
    serve_threads: int
    bulk_threads: int
    bulk_batch_size: int
    embeddings_dir: Path
    fidelity_samples: int
    latency_samples: int


class CeilingCfg(_Strict):
    run_name: str
    # Splits the "other models' outcomes" predictor is scored on (fit on train).
    score_on: list[str]
    bootstrap_resamples: int


class KnnCfg(_Strict):
    run_name: str
    # Neighbourhood sizes; each adds mean-outcome features over the top-k train rows.
    ks: list[int]
    # Query rows per similarity block (memory: block x n_train floats).
    chunk_rows: int
    # Paired bootstrap of the AUC difference vs the baseline router.
    bootstrap_resamples: int
    # Feature sets compared; the winner is chosen on `select_on`, never eval.
    variants: list[str]
    select_on: str


class PostgenCfg(_Strict):
    run_name: str
    # Tier whose answer is scored -> the head whose label it predicts.
    heads: dict[str, str]
    tail_chars: int
    embed_max_seq_length: int
    hedges: list[str]
    refusals: list[str]
    final_markers: list[str]
    self_corrections: list[str]
    variants: list[str]
    select_on: str
    bootstrap_resamples: int


class LiveCheckCfg(_Strict):
    run_name: str
    n_prompts: int
    seed: int
    base_url: str
    api_key_env: list[str]
    answer_max_tokens: int
    timeout_s: float
    concurrency: int
    max_retries: int
    judge_model: str
    judge_max_tokens: int
    router_run: str
    router_target: str
    cache_dir: Path


class LabelPilotCfg(_Strict):
    run_name: str
    n_prompts: int
    seed: int
    splits: list[str]
    min_per_source: int
    tiers: list[str]
    require_logprobs: bool
    concurrency: int
    max_usd: float
    judge_price_in_per_mtok: float
    judge_price_out_per_mtok: float
    judge_out_tokens_est: int
    chars_per_token_est: float
    cache_dir: Path


class JevEvalCfg(_Strict):
    run_name: str
    questions_config: Path
    variants: list[str]
    base_url_env: str
    api_key_env: str
    auth_header: str
    auth_prefix: str
    max_rows_per_split: int | None
    concurrency: int
    timeout_s: float
    max_retries: int
    seed: int
    router_run: str
    price_in_per_mtok: float
    cache_dir: Path


class CalibrationCfg(_Strict):
    selection_fraction: float
    method: str
    ece_bins: int
    ece_target: float


class RoutingEvalCfg(_Strict):
    taus: list[float]
    binary_base_tier: str
    binary_up_tier: str
    binary_thresholds: list[float]
    random_seed: int
    two_step_grid: list[float]
    quality_targets: list[float]


class OutputCfg(_Strict):
    runs_dir: Path
    artifacts_dir: Path
    manifest_path: Path


class TrainConfig(_Strict):
    run_name: str
    seed: int
    data: DataCfg
    labels: LabelsCfg
    cleaning: CleaningCfg
    dedupe: DedupeCfg
    encoder: EncoderCfg
    logreg: LogregCfg
    lgbm: LgbmCfg
    lgbm_tune: LgbmTuneCfg
    onnx_router: OnnxRouterCfg
    ceiling: CeilingCfg
    knn: KnnCfg
    postgen: PostgenCfg
    live_check: LiveCheckCfg
    label_pilot: LabelPilotCfg
    jev_eval: JevEvalCfg
    calibration: CalibrationCfg
    routing_eval: RoutingEvalCfg
    output: OutputCfg

    def path(self, p: Path) -> Path:
        """Resolve a config path relative to the repo root."""
        return p if p.is_absolute() else REPO_ROOT / p


class RoleCfg(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    family: str
    sprout_column: str
    price_in_per_mtok: float
    price_out_per_mtok: float
    logprobs: bool


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    roles: dict[str, RoleCfg]
    tiers: dict[str, str]

    def tier_role(self, tier: str) -> RoleCfg:
        return self.roles[self.tiers[tier]]


def load_config(path: Path = DEFAULT_CONFIG) -> TrainConfig:
    return TrainConfig.model_validate(yaml.safe_load(path.read_text()))


def load_models(cfg: TrainConfig) -> ModelsConfig:
    raw = yaml.safe_load(cfg.path(cfg.labels.models_config).read_text())
    return ModelsConfig.model_validate(raw)
