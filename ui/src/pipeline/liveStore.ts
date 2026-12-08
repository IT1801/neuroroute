// Live pipeline state: consumes the SSE stream, keeps rolling stats per edge/node,
// and schedules particles + node flashes on the animation clock.
import { useSyncExternalStore } from "react";
import { clock, travelMs } from "../shared/clock";
import { FlashStore, MAX_PARTICLES, ParticleStore, type ParticleVariant } from "../shared/particles";
import { newAgg, Ring, type Agg } from "../shared/stats";
import type { PipelineHello, RequestStart, Risk, RouterVersion, Span, Tier, TraceEnd } from "../shared/types";
import { Simulator, type PipelineEvent } from "./simulator";
import { EDGES, EDGE_IDS, fromForSpan, nodeForSpan, type ReqSeen } from "./topology";

export const TIER_COLOR: Record<Tier, string> = {
  T0: "var(--tier-T0)",
  T1: "var(--tier-T1)",
  T2: "var(--tier-T2)",
  T3: "var(--tier-T3)",
};
const COLOR_NEUTRAL = "var(--ink-2)";
const COLOR_DISCARDED = "var(--ink-3)";
const COLOR_BACK = "var(--status-warning)";
const COLOR_ABSTAIN = "var(--status-critical)";
const EXIT_TRAVEL_MS = 520;
const MAX_REQS = 300;
const MAX_FEED = 60;
const THROUGHPUT_WINDOW_MS = 30_000;
const NOTIFY_MS = 200;

export interface ReqState {
  id: string;
  start?: RequestStart;
  spans: Span[];
  trace?: TraceEnd;
  arrive: Map<string, number>;
  seen: ReqSeen;
  animate: boolean;
  tier: Tier | null;
}

export interface FeedItem {
  id: string;
  text: string;
  risk: Risk | null;
  tierPath: Tier[];
  status: string;
  ms: number | null;
  usd: number;
  scenario?: string;
}

export type Selection = { type: "edge" | "node"; id: string } | null;

export interface EdgeWeight {
  id: string;
  weight: number;
  traffic: number;
  cost: number;
  risk: number;
}

class PipelineStore {
  hello: PipelineHello | null = null;
  connected = false;
  error: string | null = null;

  edges = new Map<string, Agg>();
  nodes = new Map<string, Agg>();
  tools = new Map<string, Agg>();
  reqs = new Map<string, ReqState>();
  feed: FeedItem[] = [];

  requests = 0;
  finished = 0;
  totalUsd = 0;
  /** Sum of total_usd over finished traces. */
  finishedUsd = 0;
  e2e = new Ring(500);
  finalTier: Record<Tier, number> = { T0: 0, T1: 0, T2: 0, T3: 0 };
  escalated = 0;
  abstained = 0;
  traceTimes: number[] = [];

  particles = new ParticleStore();
  flashes = new FlashStore();

  selected: Selection = null;
  selectedReq: string | null = null;
  /** The query bar's V1 / V2 choice; labels the graph when no request is focused (D-046). */
  queryVersion: RouterVersion = "v1";

  private es: EventSource | null = null;
  /** In-browser simulator, running while the stream's source is "simulated" (D-028). */
  sim: Simulator | null = null;
  source: "auto" | "live" | "simulated" = "auto";
  private version = 0;
  private listeners = new Set<() => void>();
  private notifyTimer: number | null = null;
  private weightsCache: { v: number; list: EdgeWeight[]; map: Map<string, EdgeWeight> } | null = null;

  // ---------------------------------------------------------------- subscription

  subscribe = (l: () => void) => {
    this.listeners.add(l);
    return () => {
      this.listeners.delete(l);
    };
  };

  getVersion = () => this.version;

  private notify(immediate = false) {
    if (immediate) {
      this.version++;
      this.listeners.forEach((l) => l());
      return;
    }
    if (this.notifyTimer != null) return;
    this.notifyTimer = window.setTimeout(() => {
      this.notifyTimer = null;
      this.version++;
      this.listeners.forEach((l) => l());
    }, NOTIFY_MS);
  }

  // ---------------------------------------------------------------- connection

  connect(source: "auto" | "live" | "simulated" = "auto") {
    // Idempotent: switching tabs remounts the view but keeps the stream.
    if (this.es && this.source === source && this.es.readyState !== EventSource.CLOSED) return;
    this.es?.close();
    this.stopSim();
    this.source = source;
    const q = source === "auto" ? "" : `?source=${source}`;
    const es = new EventSource(`/api/stream/pipeline${q}`);
    this.es = es;
    es.addEventListener("hello", (ev) => {
      const h: PipelineHello = JSON.parse((ev as MessageEvent).data);
      if (this.hello && this.hello.source !== h.source) this.reset();
      this.hello = h;
      if (h.source === "simulated") this.startSim(h);
      else this.stopSim();
      this.connected = true;
      this.error = null;
      this.notify(true);
    });
    es.addEventListener("request", (ev) => this.onRequest(JSON.parse((ev as MessageEvent).data)));
    es.addEventListener("span", (ev) => this.onSpan(JSON.parse((ev as MessageEvent).data)));
    es.addEventListener("trace", (ev) => this.onTrace(JSON.parse((ev as MessageEvent).data)));
    es.onerror = () => {
      this.connected = false;
      this.error = "stream disconnected — retrying";
      this.notify(true);
    };
  }

  private startSim(h: PipelineHello) {
    if (this.sim) return;
    const emit = (e: PipelineEvent) => {
      if (e.type === "request") this.onRequest(e.data);
      else if (e.type === "span") this.onSpan(e.data);
      else this.onTrace(e.data);
    };
    this.sim = new Simulator({ simulator: h.simulator, models: h.models }, emit);
    this.sim.start();
  }

  private stopSim() {
    this.sim?.stop();
    this.sim = null;
  }

  reset() {
    this.edges.clear();
    this.nodes.clear();
    this.tools.clear();
    this.reqs.clear();
    this.feed = [];
    this.requests = 0;
    this.finished = 0;
    this.totalUsd = 0;
    this.finishedUsd = 0;
    this.e2e = new Ring(500);
    this.finalTier = { T0: 0, T1: 0, T2: 0, T3: 0 };
    this.escalated = 0;
    this.abstained = 0;
    this.traceTimes = [];
    this.particles.clear();
    this.flashes.clear();
    this.selectedReq = null;
    this.notify(true);
  }

  // ---------------------------------------------------------------- events

  private req(id: string): ReqState {
    let r = this.reqs.get(id);
    if (!r) {
      r = {
        id,
        spans: [],
        arrive: new Map(),
        seen: { nodes: new Set(), attemptNodes: new Map() },
        // Hidden tab or a flood: keep the stats, skip the animation.
        animate: document.visibilityState === "visible" && this.particles.size < MAX_PARTICLES,
        tier: null,
      };
      this.reqs.set(id, r);
      this.requests++;
      this.feed.unshift({ id, text: "", risk: null, tierPath: [], status: "running", ms: null, usd: 0 });
      if (this.feed.length > MAX_FEED) this.feed.pop();
      this.prune();
    }
    return r;
  }

  private prune() {
    if (this.reqs.size <= MAX_REQS) return;
    for (const [id, r] of this.reqs) {
      if (r.trace && id !== this.selectedReq) this.reqs.delete(id);
      if (this.reqs.size <= MAX_REQS) break;
    }
  }

  private feedItem(id: string): FeedItem | undefined {
    return this.feed.find((f) => f.id === id);
  }

  onRequest(start: RequestStart) {
    const r = this.req(start.request_id);
    r.start = start;
    const f = this.feedItem(start.request_id);
    if (f) {
      f.text = start.text;
      f.risk = start.risk;
      f.scenario = start.scenario;
    }
    if (r.animate) {
      r.arrive.set("input", clock.vt);
      this.flashes.add("input", clock.vt, COLOR_NEUTRAL);
    }
    this.notify();
  }

  onSpan(s: Span) {
    const r = this.req(s.request_id);
    if (!r.arrive.has("input")) r.arrive.set("input", clock.vt);
    const node = nodeForSpan(s);
    const froms = fromForSpan(s, node, r.seen).filter((f) => EDGE_IDS.has(`${f}->${node}`));
    r.spans.push(s);
    r.seen.nodes.add(node);
    const an = r.seen.attemptNodes.get(s.attempt) ?? new Set<string>();
    an.add(node);
    r.seen.attemptNodes.set(s.attempt, an);
    if (s.tier) r.tier = s.tier;

    // Stats: latency and cost go to the critical-path edge; others count traversal.
    froms.forEach((f, i) => {
      const id = `${f}->${node}`;
      const a = this.edges.get(id) ?? newAgg();
      a.count++;
      if (i === 0) {
        a.lat.push(s.duration_ms);
        a.usd += s.usd;
      }
      this.edges.set(id, a);
    });
    const na = this.nodes.get(node) ?? newAgg();
    na.count++;
    na.lat.push(s.duration_ms);
    na.usd += s.usd;
    this.nodes.set(node, na);
    if (node === "tools") {
      const name = (s.meta?.tool as string) ?? s.name;
      const ta = this.tools.get(name) ?? newAgg();
      ta.count++;
      ta.lat.push(s.duration_ms);
      ta.usd += s.usd;
      this.tools.set(name, ta);
    }
    this.totalUsd += s.usd;
    const f = this.feedItem(s.request_id);
    if (f) {
      f.usd += s.usd;
      // Each planner span opens an attempt at its tier.
      if (node === "planner" && s.tier) f.tierPath = [...f.tierPath, s.tier];
      if (node === "cache") f.tierPath = ["T0"];
    }

    // Animation
    if (r.animate) {
      const color = s.meta?.discarded
        ? COLOR_DISCARDED
        : s.tier
          ? TIER_COLOR[s.tier]
          : r.tier
            ? TIER_COLOR[r.tier]
            : COLOR_NEUTRAL;
      const dur = travelMs(s.duration_ms);
      let arrival = 0;
      for (const f of froms) {
        const id = `${f}->${node}`;
        const t0 = Math.max(r.arrive.get(f) ?? clock.vt, clock.vt);
        const variant: ParticleVariant = s.meta?.discarded ? "discarded" : f === "escalation" ? "back" : "normal";
        this.particles.add({ edge: id, t0, dur, color: variant === "back" ? COLOR_BACK : color, variant });
        arrival = Math.max(arrival, t0 + dur);
      }
      if (!froms.length) arrival = clock.vt;
      // Re-plans move the planner arrival forward; parallel tools keep the latest.
      r.arrive.set(node, Math.max(r.arrive.get(node) ?? 0, arrival));
      this.flashes.add(node, arrival, color);
      if (node === "tools") this.flashes.add(`tools:${(s.meta?.tool as string) ?? s.name}`, arrival, color);
    }
    this.notify();
  }

  onTrace(t: TraceEnd) {
    const r = this.req(t.request_id);
    r.trace = t;
    this.finished++;
    this.finishedUsd += t.total_usd;
    this.e2e.push(t.total_ms);
    const last = t.tier_path[t.tier_path.length - 1];
    if (last) this.finalTier[last]++;
    if (t.tier_path.length > 1) this.escalated++;
    const abstain = t.final_status === "low_confidence";
    if (abstain) this.abstained++;
    const now = Date.now();
    this.traceTimes.push(now);
    while (this.traceTimes.length && now - this.traceTimes[0] > THROUGHPUT_WINDOW_MS) this.traceTimes.shift();

    const from = t.tier_path.length === 1 && t.tier_path[0] === "T0" ? "cache" : "escalation";
    const to = abstain ? "abstain" : "response";
    const id = `${from}->${to}`;
    const a = this.edges.get(id) ?? newAgg();
    a.count++;
    this.edges.set(id, a);
    const na = this.nodes.get(to) ?? newAgg();
    na.count++;
    na.lat.push(t.total_ms);
    na.usd += t.total_usd;
    this.nodes.set(to, na);

    const f = this.feedItem(t.request_id);
    if (f) {
      f.tierPath = t.tier_path;
      f.status = t.final_status;
      f.ms = t.total_ms;
      f.usd = t.total_usd;
    }
    if (r.animate) {
      const color = abstain ? COLOR_ABSTAIN : last ? TIER_COLOR[last] : COLOR_NEUTRAL;
      const t0 = Math.max(r.arrive.get(from) ?? clock.vt, clock.vt);
      this.particles.add({ edge: id, t0, dur: EXIT_TRAVEL_MS, color, variant: "exit" });
      this.flashes.add(to, t0 + EXIT_TRAVEL_MS, color);
    }
    this.notify();
  }

  // ---------------------------------------------------------------- derived

  inFlight(): number {
    let n = 0;
    for (const r of this.reqs.values()) if (!r.trace) n++;
    return n;
  }

  throughput(): number {
    if (this.traceTimes.length < 2) return this.traceTimes.length / (THROUGHPUT_WINDOW_MS / 1000);
    const span = Math.max(1000, Date.now() - this.traceTimes[0]);
    return this.traceTimes.length / (span / 1000);
  }

  /** weight = w_traffic·traffic + w_cost·cost_share + w_risk·criticality (config/base/dag_ui.yaml). */
  weights(): { list: EdgeWeight[]; map: Map<string, EdgeWeight> } {
    if (this.weightsCache?.v === this.version) return this.weightsCache;
    const h = this.hello;
    const wT = h?.weights.w_traffic ?? 0;
    const wC = h?.weights.w_cost ?? 0;
    const wR = h?.weights.w_risk ?? 0;
    let usd = 0;
    for (const a of this.edges.values()) usd += a.usd;
    const list = EDGES.map((e) => {
      const a = this.edges.get(e.id);
      const traffic = this.requests ? Math.min(1, (a?.count ?? 0) / this.requests) : 0;
      const cost = usd > 0 ? (a?.usd ?? 0) / usd : 0;
      const risk = h?.criticality[e.id] ?? 0;
      return { id: e.id, traffic, cost, risk, weight: Math.min(1, wT * traffic + wC * cost + wR * risk) };
    });
    list.sort((x, y) => y.weight - x.weight);
    this.weightsCache = { v: this.version, list, map: new Map(list.map((w) => [w.id, w])) };
    return this.weightsCache;
  }

  select(sel: Selection) {
    this.selected = sel;
    this.notify(true);
  }

  setQueryVersion(v: RouterVersion) {
    if (v === this.queryVersion) return;
    this.queryVersion = v;
    this.notify(true);
  }

  /** The version a request ran with: announced at its start, repeated in its trace. */
  versionOf(r: ReqState): RouterVersion | undefined {
    return r.start?.version ?? r.trace?.version;
  }

  selectReq(id: string | null) {
    this.selectedReq = id;
    this.notify(true);
  }

  latestFinished(): ReqState | undefined {
    for (const f of this.feed) {
      const r = this.reqs.get(f.id);
      if (r?.trace) return r;
    }
    return undefined;
  }
}

export const pipeline = new PipelineStore();

export function usePipeline(): PipelineStore {
  useSyncExternalStore(pipeline.subscribe, pipeline.getVersion);
  return pipeline;
}
