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
  { id: "input", label: "Input", stage: "entry", group: "entry", x: 0, y: 0, blurb: "text · image · audio" },
  { id: "ingest", label: "Ingest", stage: "1", group: "stage", x: 240, y: 0, blurb: "normalise → Request" },
  { id: "modality", label: "Modality", stage: "1b", group: "stage", x: 480, y: -210, blurb: "vision / audio → text" },
  { id: "signals", label: "Signals", stage: "2", group: "stage", x: 480, y: 0, blurb: "length · risk · cache probe" },
  { id: "cache", label: "Reflex cache", stage: "T0", group: "tier0", tier: "T0", x: 740, y: 230, blurb: "cache / template hit" },
  { id: "estimator", label: "Estimator", stage: "3", group: "judge", x: 740, y: 0, blurb: "difficulty · risk · tools" },
  { id: "planner", label: "Planner", stage: "4", group: "stage", x: 1000, y: 0, blurb: "tier → plan DAG + budget" },
  { id: "small", label: "Small model", stage: "T1", group: "model", role: "small", tier: "T1", x: 1290, y: -210, blurb: "direct answer" },
  { id: "tools", label: "Tools", stage: "5", group: "tools", x: 1290, y: 170, blurb: "parallel prefetch" },
  { id: "medium", label: "Medium model", stage: "T2", group: "model", role: "medium", tier: "T2", x: 1580, y: 60, blurb: "tool-augmented" },
  { id: "large", label: "Large model", stage: "T3", group: "model", role: "large", tier: "T3", x: 1580, y: 300, blurb: "deliberate" },
  { id: "verifier", label: "Verifier", stage: "T3", group: "model", role: "verifier", tier: "T3", x: 1850, y: 300, blurb: "different family (D-008)" },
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
  e("modality", "signals"),
  e("signals", "cache"),
  e("signals", "estimator"),
  e("signals", "small", "spec"),
  e("estimator", "planner"),
  e("planner", "small"),
  e("planner", "tools"),
  e("planner", "medium"),
  e("planner", "large"),
  e("tools", "medium"),
  e("tools", "large"),
  e("large", "verifier"),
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

/** Graph node for a span. The simulator sets meta.node; real spans fall back to kind/name. */
export function nodeForSpan(s: Span): string {
  if (s.meta?.node) return s.meta.node;
  switch (s.kind) {
    case "tool":
      return "tools";
    case "model": {
      const n = s.name.toLowerCase();
      if (n.includes("vision") || n.includes("audio")) return "modality";
      for (const role of ["small", "medium", "large", "verifier"]) if (n.includes(role)) return role;
      return s.tier ? (TIER_ROLE[s.tier] ?? "small") : "small";
    }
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
    case "signals":
      return [seen.nodes.has("modality") ? "modality" : "ingest"];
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
      return [inAttempt.has("tools") ? "tools" : "planner"];
    case "verifier":
      return ["large"];
    case "confidence":
      if (inAttempt.has("verifier")) return ["verifier"];
      return [s.tier ? (TIER_ROLE[s.tier] ?? "small") : "small"];
    case "escalation":
      return ["confidence"];
    default:
      return [];
  }
}
