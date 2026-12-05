// Loads config/base/dag_ui.yaml + models.yaml, and the measured estimator latency.
import fs from "node:fs";
import path from "node:path";
import { parse } from "yaml";
import type { ModelInfo, Risk, Tier } from "../src/shared/types";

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
  speculative_share: number;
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

export interface DagUiConfig {
  live: { spans_path: string; source: "auto" | "live" | "simulated"; fresh_seconds: number; poll_ms: number };
  query: { api_url: string; default_mode: "replay" | "live"; history_max: number };
  training: {
    runs_dir: string;
    manifest_path: string;
    poll_ms: number;
    jev_price_in_per_mtok: number;
    criticality: Record<string, number>;
  };
  weights: {
    w_traffic: number;
    w_cost: number;
    w_risk: number;
    criticality: Record<string, number>;
    label_top_k: number;
  };
  simulator: SimConfig;
  models: Record<string, ModelInfo>;
  /** Run id the estimator latency was read from, or null when config values are used. */
  estimatorMeasuredFrom: string | null;
  repoRoot: string;
}

function readYaml(file: string): any {
  return parse(fs.readFileSync(file, "utf8"));
}

/** Latest train_lgbm run with a router_total latency measurement. */
function measuredRouterLatency(runsDir: string): { run: string; p50: number; p95: number } | null {
  if (!fs.existsSync(runsDir)) return null;
  const runs = fs
    .readdirSync(runsDir)
    .filter((d) => /^sprout-lgbm-v\d/.test(d))
    .sort();
  for (const run of runs.reverse()) {
    const file = path.join(runsDir, run, "report.json");
    if (!fs.existsSync(file)) continue;
    try {
      const total = JSON.parse(fs.readFileSync(file, "utf8"))?.latency?.router_total;
      if (typeof total?.p50_ms === "number" && typeof total?.p95_ms === "number") {
        return { run, p50: total.p50_ms, p95: total.p95_ms };
      }
    } catch {
      // A report mid-write is not valid JSON yet; the next poll picks it up.
      continue;
    }
  }
  return null;
}

export function loadConfig(repoRoot: string): DagUiConfig {
  const ui = readYaml(path.join(repoRoot, "config/base/dag_ui.yaml"));
  const modelsYaml = readYaml(path.join(repoRoot, "config/base/models.yaml"));

  const models: Record<string, ModelInfo> = {};
  // models.yaml `roles` (SPROUT tier models) and `extra_roles` (e.g. vision_verifier).
  for (const [role, m] of Object.entries<any>({ ...(modelsYaml.extra_roles ?? {}), ...(modelsYaml.roles ?? {}) })) {
    models[role] = {
      model: m.model,
      family: m.family,
      price_in_per_mtok: m.price_in_per_mtok,
      price_out_per_mtok: m.price_out_per_mtok,
    };
  }
  // Roles models.yaml does not define yet (dag_ui.yaml `extra_roles`). models.yaml wins
  // once it has the role. `price_as` borrows a models.yaml role's prices.
  for (const [role, m] of Object.entries<any>(ui.extra_roles ?? {})) {
    if (models[role]) continue;
    const base = m.price_as ? models[m.price_as] : undefined;
    models[role] = {
      model: m.model,
      family: m.family,
      price_in_per_mtok: m.price_in_per_mtok ?? base?.price_in_per_mtok ?? 0,
      price_out_per_mtok: m.price_out_per_mtok ?? base?.price_out_per_mtok ?? 0,
    };
  }

  const sim: SimConfig = ui.simulator;
  let estimatorMeasuredFrom: string | null = null;
  if (sim.estimator.measured_from === "train_lgbm") {
    const m = measuredRouterLatency(path.join(repoRoot, ui.training.runs_dir));
    if (m) {
      sim.estimator.p50_ms = m.p50;
      sim.estimator.p95_ms = m.p95;
      estimatorMeasuredFrom = m.run;
    }
  }

  return {
    live: ui.live,
    query: ui.query,
    training: ui.training,
    weights: ui.weights,
    simulator: sim,
    models,
    estimatorMeasuredFrom,
    repoRoot,
  };
}
