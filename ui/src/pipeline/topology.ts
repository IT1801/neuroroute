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
  // Media (stage 1b): Modality detects the type (sniff / ffprobe, media_fetch, image_prep),
  // then fans out to OCR / Keyframes / ASR, or straight on to Signals (vision route).
  { id: "modality", label: "Modality", stage: "1b", group: "stage", x: 240, y: -330, blurb: "detect · fetch · prep media" },
  { id: "keyframes", label: "Keyframes", stage: "1c", group: "stage", x: 480, y: -620, blurb: "video → frames" },
  { id: "ocr", label: "OCR", stage: "1c", group: "stage", x: 480, y: -470, blurb: "image → text" },
  { id: "asr", label: "ASR", stage: "1c", group: "stage", x: 480, y: -320, blurb: "speech → text" },
  { id: "signals", label: "Signals", stage: "2", group: "stage", x: 480, y: 0, blurb: "length · risk · cache probe" },
  { id: "cache", label: "Reflex cache", stage: "T0", group: "tier0", tier: "T0", x: 740, y: 230, blurb: "cache / template hit" },
  { id: "estimator", label: "Estimator", stage: "3", group: "judge", x: 740, y: 0, blurb: "difficulty · risk · tools" },
  { id: "planner", label: "Planner", stage: "4", group: "stage", x: 1000, y: 0, blurb: "tier → plan DAG + budget" },
  { id: "vision_large", label: "Vision large", stage: "T3", group: "model", role: "large", tier: "T3", x: 1580, y: -620, blurb: "vision · deliberate" },
  { id: "vision_medium", label: "Vision medium", stage: "T1–T2", group: "model", role: "medium", tier: "T2", x: 1580, y: -400, blurb: "vision · direct" },
  { id: "small", label: "Small model", stage: "T1", group: "model", role: "small", tier: "T1", x: 1290, y: -210, blurb: "direct answer" },
  { id: "tools", label: "Tools", stage: "5", group: "tools", x: 1290, y: 170, blurb: "parallel prefetch" },
  { id: "medium", label: "Medium model", stage: "T2", group: "model", role: "medium", tier: "T2", x: 1580, y: 60, blurb: "tool-augmented" },
  { id: "large", label: "Large model", stage: "T3", group: "model", role: "large", tier: "T3", x: 1580, y: 300, blurb: "deliberate" },
  // No fixed role: the verifier model depends on the draft's family (simulator.verifier_for).
  { id: "verifier", label: "Verifier", stage: "all", group: "model", x: 1850, y: -160, blurb: "other family than the draft (D-008)" },
  { id: "confidence", label: "Confidence", stage: "6", group: "judge", x: 2120, y: 0, blurb: "fuse signals vs threshold" },
  { id: "escalation", label: "Escalation", stage: "7", group: "judge", x: 2380, y: 0, blurb: "stop · escalate · abstain" },
  { id: "response", label: "Response", stage: "exit", group: "exit", x: 2650, y: -120, blurb: "answer + trace" },
  { id: "abstain", label: "Abstain", stage: "exit", group: "exit", x: 2650, y: 140, blurb: "not confident enough" },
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
  e("ingest", "modality"),
  e("modality", "ocr"),
  e("modality", "keyframes"),
  e("modality", "asr"),
  // Vision route: media that needs no extraction goes on to Signals directly.
  e("modality", "signals"),
  e("ocr", "signals"),
  e("asr", "signals"),
  e("keyframes", "signals"),
  e("signals", "cache"),
  e("signals", "estimator"),
  e("signals", "small", "spec"),
  e("estimator", "planner"),
  e("planner", "small"),
  e("planner", "tools"),
  e("planner", "medium"),
  e("planner", "large"),
  e("planner", "vision_medium"),
  e("planner", "vision_large"),
  e("tools", "medium"),
  e("tools", "large"),
  e("tools", "vision_medium"),
  e("tools", "vision_large"),
  // The verifier runs at every tier (different family, D-008).
  e("small", "verifier"),
  e("medium", "verifier"),
  e("large", "verifier"),
  e("vision_medium", "verifier"),
  e("vision_large", "verifier"),
  // Direct paths stay for drafts a plan does not verify (e.g. real spans without a verifier).
  e("small", "confidence"),
  e("medium", "confidence"),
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
export function nodeForSpan(s: Span): string {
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
export function fromForSpan(s: Span, node: string, seen: ReqSeen): string[] {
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
      const media = MEDIA_NODES.filter((m) => seen.nodes.has(m));
      if (media.length) return media;
      return [seen.nodes.has("modality") ? "modality" : "ingest"];
    }
    case "cache":
    case "estimator":
      return ["signals"];
    case "planner":
      return [s.attempt > 0 ? "escalation" : "estimator"];
    case "tools":
      return ["planner"];
    case "small":
      return [seen.nodes.has("planner") ? "planner" : "signals"];
    case "medium":
    case "large":
    case "vision_medium":
    case "vision_large":
      return [inAttempt.has("tools") ? "tools" : "planner"];
    case "verifier":
      return [MODEL_NODES.find((m) => inAttempt.has(m)) ?? (s.tier ? (TIER_ROLE[s.tier] ?? "large") : "large")];
    case "confidence":
      if (inAttempt.has("verifier")) return ["verifier"];
      return [MODEL_NODES.find((m) => inAttempt.has(m)) ?? (s.tier ? (TIER_ROLE[s.tier] ?? "small") : "small")];
    case "escalation":
      return ["confidence"];
    default:
      return [];
  }
}
