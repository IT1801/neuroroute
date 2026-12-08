// Wire types shared by the data server (ui/server) and the React app.
// Span and Trace mirror docs/05 and docs/04. Graph-only hints live in `meta`.

export type Tier = "T0" | "T1" | "T2" | "T3";
export type Risk = "none" | "low" | "medium" | "high" | "critical";
export type SpanKind =
  | "ingest"
  | "modality"
  | "signals"
  | "cache"
  | "estimator"
  | "planner"
  | "model"
  | "tool"
  | "verifier"
  | "confidence"
  | "escalation";

export interface SpanMeta {
  /** Graph node this span belongs to. Inferred from kind/name when absent. */
  node?: string;
  /** Predecessor nodes; the first one is on the critical path. */
  from?: string[];
  tool?: string;
  /** Verifier spans: the verifier model id (models.yaml role `verifier`). */
  verifier_model?: string;
  discarded?: boolean;
  decision?: "terminate" | "escalate" | "abstain";
  confidence?: number;
  threshold?: number;
  [key: string]: unknown;
}

export interface Span {
  span_id: string;
  request_id: string;
  parent_id: string | null;
  kind: SpanKind;
  name: string;
  tier: Tier | null;
  attempt: number;
  started_at: number;
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  usd: number;
  cache_hit: boolean;
  ok: boolean;
  error: string | null;
  meta: SpanMeta;
}

/** v1 = trained router + LLM verifier; v2 = Jev routes and checks (D-036). */
export type RouterVersion = "v1" | "v2";

/** Version names shown in the UI (D-046). */
export const VERSION_NAME: Record<RouterVersion, string> = { v1: "V1 · Trained router", v2: "V2 · Jev" };

export interface RequestStart {
  request_id: string;
  text: string;
  risk: Risk;
  modality: string[];
  started_at: number;
  scenario?: string;
  /** Real pipeline only (D-046); simulated requests have none (they model V1). */
  version?: RouterVersion;
}

export type FinalStatus =
  | "ok"
  | "low_confidence"
  | "unverified"
  | "escalation_limit"
  | "budget_exhausted"
  | "no_improvement";

export interface TraceEnd {
  request_id: string;
  tier_path: Tier[];
  final_status: FinalStatus | string;
  total_ms: number;
  total_usd: number;
  risk?: Risk;
  degraded?: boolean;
  version?: RouterVersion;
}

export interface ModelInfo {
  model: string;
  family: string;
  price_in_per_mtok: number;
  price_out_per_mtok: number;
}

export interface PipelineHello {
  source: "live" | "simulated";
  reason: string;
  weights: { w_traffic: number; w_cost: number; w_risk: number };
  criticality: Record<string, number>;
  label_top_k: number;
  estimator_label: string;
  estimator_measured: string | null;
  models: Record<string, ModelInfo>;
  tools: string[];
  scenarios: { id: string; label: string }[];
  query: { default_mode: "replay" | "live"; history_max: number };
  live_requires_passcode: boolean;
  /** Greeting chip (T0). The 40 recorded prompts come from GET /v1/replay/prompts (D-047). */
  examples: string[];
  /** dag_ui.yaml `simulator`; the browser runs the simulator from it (D-028). */
  simulator: import("./simConfig").SimConfig;
  arrivals_per_second: number;
  max_arrivals_per_second: number;
}

// ---------------------------------------------------------------- training

export type TrainingScript =
  | "train_tier"
  | "tune_lgbm"
  | "tune_seeds"
  | "train_lgbm"
  | "onnx_router"
  | "jev_eval"
  | "live_check";

export interface Metric {
  label: string;
  value: number;
  fmt: "auc" | "pct" | "ms" | "mb" | "usd" | "int" | "s";
}

export interface TrainingRun {
  run_id: string;
  script: TrainingScript;
  ts: number;
  total_seconds: number | null;
  usd: number;
  rows: Record<string, number> | null;
  metrics: Metric[];
  stub: boolean;
}

export interface TrainingFiles {
  sprout_parquets: number;
  labels_mb: number | null;
  embedding_files: number;
  jev_cache_rows: number;
}

export interface TrainingSnapshot {
  runs: TrainingRun[];
  manifest_heads: number;
  files: TrainingFiles;
  weights: { w_traffic: number; w_cost: number; w_risk: number; criticality: Record<string, number> };
  generated_at: number;
}
