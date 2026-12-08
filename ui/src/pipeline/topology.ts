// The request pipeline as a graph: docs/01 stages, docs/03 tiers, docs/04 escalation.
import type { Span, Tier } from "../shared/types";
import type { EdgeVariant } from "../shared/AnimatedEdge";

export type NodeGroup = "entry" | "stage" | "tier0" | "model" | "tools" | "judge" | "exit";

export interface PNodeDef {
  id: string;
  label: string;
  stage: string;
  group: NodeGroup;
  /** Model role in models.yaml, for subtitle and price. */
  role?: string;
  tier?: Tier;
  x: number;
  y: number;
  blurb: string;
  /** Subtitle when the shown request ran V2 (Jev routes and checks, D-036 / D-046). */
  v2?: string;
}

export interface PEdgeDef {
  id: string;
  from: string;
  to: string;
  variant: EdgeVariant;
  lane?: number;
}

export const NODES: PNodeDef[] = [
  { id: "input", label: "Input", stage: "entry", group: "entry", x: 0, y: 0, blurb: "text · image · video · audio" },
  { id: "ingest", label: "Ingest", stage: "1", group: "stage", x: 240, y: 0, blurb: "normalise → Request" },
  // Media (stage 1b), collapsed into one node (user decision 2026-12-06, D-027): type
  // detection, fetch, OCR, video keyframes and speech-to-text. Vision answers come from the
  // same gpt-4o-mini / gpt-4o models, so they show on the Medium / Large nodes.
  { id: "media", label: "Media", stage: "1b", group: "stage", x: 240, y: -260, blurb: "image · audio · video → text" },
  // Order and edges follow pipeline/orchestrator.py: ingest -> signals -> T0 cache probe ->
  // estimator -> planner -> [tools] -> model -> verifier -> confidence -> escalation.
  // Signals are recorded in the trace only; they do not route (orchestrator `_signals`).
  { id: "signals", label: "Signals", stage: "2", group: "stage", x: 480, y: 0, blurb: "length · language · trace only" },
  // Every request is probed; a hit answers at T0, a miss goes on to the estimator.
  { id: "cache", label: "Reflex cache", stage: "T0", group: "tier0", tier: "T0", x: 740, y: 0, blurb: "template / verified-answer hit" },
  // V1 subtitle comes from dag_ui.yaml simulator.estimator.label (PipelineNode).
  { id: "estimator", label: "Estimator", stage: "3", group: "judge", x: 1000, y: 0, blurb: "difficulty · risk · tools", v2: "V2 · Jev: one routing call" },
  { id: "planner", label: "Planner", stage: "4", group: "stage", x: 1260, y: 0, blurb: "tier → plan DAG + budget" },
  { id: "small", label: "Small model", stage: "T1", group: "model", role: "small", tier: "T1", x: 1550, y: -210, blurb: "direct answer, no tools" },
  { id: "tools", label: "Tools", stage: "5", group: "tools", x: 1550, y: 170, blurb: "prefetch · model tool calls" },
  { id: "medium", label: "Medium model", stage: "T2", group: "model", role: "medium", tier: "T2", x: 1840, y: 60, blurb: "tools ≤ 1 round" },
  { id: "large", label: "Large model", stage: "T3", group: "model", role: "large", tier: "T3", x: 1840, y: 300, blurb: "tools ≤ 2 rounds" },
  // No fixed role: the verifier model depends on the draft's family (simulator.verifier_for).
  // V1: an LLM from another family (D-008); V2: Jev (D-036). Every draft is verified.
  { id: "verifier", label: "Verifier", stage: "all", group: "model", x: 2110, y: -160, blurb: "V1 · LLM, other family", v2: "V2 · Jev checks the answer" },
  { id: "confidence", label: "Confidence", stage: "6", group: "judge", x: 2380, y: 0, blurb: "verifier verdict → pass / fail" },
  { id: "escalation", label: "Escalation", stage: "7", group: "judge", x: 2640, y: 0, blurb: "stop · escalate · abstain" },
  // D-032: a FAIL at T3 still returns the answer, flagged unverified; abstain = no answer at all.
  { id: "response", label: "Response", stage: "exit", group: "exit", x: 2910, y: -120, blurb: "answer (verified or flagged)" },
  { id: "abstain", label: "Abstain", stage: "exit", group: "exit", x: 2910, y: 140, blurb: "no answer at all" },
];

const e = (from: string, to: string, variant: EdgeVariant = "main", lane?: number): PEdgeDef => ({
  id: `${from}->${to}`,
  from,
  to,
  variant,
  lane,
});

export const EDGES: PEdgeDef[] = [
  e("input", "ingest"),
  e("ingest", "signals"),
  e("ingest", "media"),
  e("media", "signals"),
  e("signals", "cache"),
  // T0 miss: the estimator runs after the cache probe (orchestrator: estimator from "cache").
  e("cache", "estimator"),
  e("estimator", "planner"),
  e("planner", "small"),
  e("planner", "tools"),
  e("planner", "medium"),
  e("planner", "large"),
  // tools -> model: prefetched results feed the first turn, and a tool-call round returns.
  e("tools", "medium"),
  e("tools", "large"),
  // The model's own tool calls (executor `_reactive`, T2 / T3 only; T1 gets no tools).
  e("medium", "tools", "call", 450),
  e("large", "tools", "call", 480),
  // Every draft is verified (the planner always adds the verify node), then scored.
  e("small", "verifier"),
  e("medium", "verifier"),
  e("large", "verifier"),
  e("verifier", "confidence"),
  e("confidence", "escalation"),
  e("escalation", "response", "exit"),
  e("escalation", "abstain", "exit"),
  e("cache", "response", "exit", 520),
  // The only cycle (docs/01): bounded re-plan one tier up.
  e("escalation", "planner", "back", -430),
];

export const EDGE_IDS = new Set(EDGES.map((x) => x.id));

export const TIER_ROLE: Record<Tier, string | null> = { T0: null, T1: "small", T2: "medium", T3: "large" };

/** Model nodes in the order a verifier looks back for its draft (most specific first). */
const MODEL_NODES = ["vision_large", "vision_medium", "large", "medium", "small"];
/** Extraction branches off Modality, in the order Signals picks its critical-path predecessor. */
const MEDIA_NODES = ["keyframes", "ocr", "asr"];

/** Graph node for a span. The simulator sets meta.node; real spans fall back to kind/name. */
function rawNodeForSpan(s: Span): string {
  if (s.meta?.node) return s.meta.node;
  const n = s.name.toLowerCase();
  switch (s.kind) {
    case "tool":
      return "tools";
    case "model": {
      if (n.includes("vision")) return s.tier === "T3" || n.includes("large") ? "vision_large" : "vision_medium";
      if (n.includes("ocr")) return "ocr";
      if (n.includes("asr") || n.includes("whisper") || n.includes("audio")) return "asr";
      for (const role of ["small", "medium", "large", "verifier"]) if (n.includes(role)) return role;
      return s.tier ? (TIER_ROLE[s.tier] ?? "small") : "small";
    }
    case "modality":
    case "ingest":
      if (n.includes("ocr")) return "ocr";
      if (n.includes("keyframe") || n.includes("video")) return "keyframes";
      if (n.includes("asr") || n.includes("audio") || n.includes("speech")) return "asr";
      return s.kind === "modality" ? "modality" : "ingest";
    default:
      return s.kind;
  }
}

export interface ReqSeen {
  nodes: Set<string>;
  /** Node set per attempt, for real spans that lack meta.from. */
  attemptNodes: Map<number, Set<string>>;
}

/** Predecessors for a span: meta.from when present, else the docs/01 topology. */
function rawFromForSpan(s: Span, node: string, seen: ReqSeen): string[] {
  if (s.meta?.from?.length) return s.meta.from;
  const inAttempt = seen.attemptNodes.get(s.attempt) ?? new Set<string>();
  switch (node) {
    case "ingest":
      return ["input"];
    case "modality":
      return ["ingest"];
    case "ocr":
    case "keyframes":
    case "asr":
      return ["modality"];
    case "signals": {
      if (seen.nodes.has("media")) return ["media"]; // collapsed media node (D-027)
      const media = MEDIA_NODES.filter((m) => seen.nodes.has(m));
      if (media.length) return media;
      return [seen.nodes.has("modality") ? "modality" : "ingest"];
    }
    case "cache":
      return ["signals"];
    case "estimator":
      return ["cache"];
    case "planner":
      return [s.attempt > 0 ? "escalation" : "estimator"];
    case "tools":
      return ["planner"];
    case "small":
      return ["planner"];
    case "medium":
    case "large":
    case "vision_medium":
    case "vision_large":
      return [inAttempt.has("tools") ? "tools" : "planner"];
    case "verifier":
      return [MODEL_NODES.find((m) => inAttempt.has(m)) ?? (s.tier ? (TIER_ROLE[s.tier] ?? "large") : "large")];
    case "confidence":
      return ["verifier"];
    case "escalation":
      return ["confidence"];
    default:
      return [];
  }
}

/** Collapsed graph (D-027): media steps -> "media", vision models -> the same-model nodes. */
const ALIAS: Record<string, string> = {
  modality: "media",
  keyframes: "media",
  ocr: "media",
  asr: "media",
  vision_medium: "medium",
  vision_large: "large",
};
const alias = (n: string) => ALIAS[n] ?? n;
/** Raw node names, so the pre-collapse predecessor rules still apply. */
const RAW_NODE = new WeakMap<Span, string>();

export function nodeForSpan(s: Span): string {
  const raw = rawNodeForSpan(s);
  RAW_NODE.set(s, raw);
  return alias(raw);
}

export function fromForSpan(s: Span, node: string, seen: ReqSeen): string[] {
  const raw = RAW_NODE.get(s) ?? node;
  const out = rawFromForSpan(s, raw, seen).map(alias);
  return [...new Set(out)].filter((f) => f !== node);
}
