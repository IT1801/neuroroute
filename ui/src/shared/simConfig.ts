// Simulator config types (config/base/dag_ui.yaml `simulator`). The browser runs the
// simulator (D-028); the API sends this config in the pipeline stream's `hello`.
import type { ModelInfo, Risk, Tier } from "./types";

export interface Dist {
  p50_ms: number;
  p95_ms: number;
  usd?: number;
}

export interface Scenario {
  label: string;
  tier: Tier;
  risk: Risk;
  fail?: Tier[];
  tools?: string[];
  /** Key of simulator.media.kinds; pins the media branch for this request. */
  media?: string;
  text: string;
}

export interface MediaKind {
  weight: number;
  /** Span name of the Modality detection step (e.g. media_sniff, image_prep). */
  detect_span: string;
  /** Extraction branches that run in parallel after Modality and feed Signals. */
  branches: string[];
  /** Answered by the vision models (simulator.vision_role) instead of the text tiers. */
  vision: boolean;
}

export interface SimConfig {
  seed: number;
  arrivals_per_second: number;
  max_arrivals_per_second: number;
  tier_mix: Record<Tier, number>;
  risk_mix: Record<Risk, number>;
  media: { share: number; kinds: Record<string, MediaKind>; vision_extra_tokens_in: number };
  /** Tier -> models.yaml role answering vision requests. */
  vision_role: Record<Exclude<Tier, "T0">, string>;
  /** Tier -> graph node the vision answer is drawn on (tiers.yaml vision_graph_node). */
  vision_node: Record<Exclude<Tier, "T0">, string>;
  verifier_tiers: Tier[];
  estimator: Dist & { name: string; label: string; measured_from?: string; usd: number };
  stages: Record<
    | "ingest"
    | "signals"
    | "modality"
    | "ocr"
    | "keyframes"
    | "asr"
    | "cache"
    | "planner"
    | "confidence"
    | "escalation",
    Dist
  >;
  tools: Record<string, Dist & { weight: number }>;
  tool_use: Partial<Record<Tier, number>>;
  max_tools: number;
  /** Share of T2/T3 model turns that make one tool-call round themselves. */
  reactive_tool_share: number;
  models: Record<string, { ttft_p50_ms: number; ttft_p95_ms: number; tokens_per_s: number }>;
  /** Generator graph node -> the verifier role that checks it (D-008: a different family). */
  verifier_for: Record<string, string>;
  tokens_in: { p50: number; p95: number };
  tokens_out: Record<string, number>;
  fail_rate: Partial<Record<Tier, number>>;
  max_escalations: number;
  thresholds: Record<Risk, number>;
  scenarios: Record<string, Scenario>;
}

/** What the simulator needs: dag_ui.yaml `simulator` and the merged model roles. */
export interface SimInput {
  simulator: SimConfig;
  models: Record<string, ModelInfo>;
}
