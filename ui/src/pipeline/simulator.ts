// Span simulator: emits docs/05 Spans in real time, following the docs/01 pipeline
// and docs/04 escalation rules. Runs in the browser (D-028) for the Simulated view.
// Every number comes from config/base/dag_ui.yaml or models.yaml.
import type { Dist, Scenario, SimConfig, SimInput } from "../shared/simConfig";
import type { RequestStart, Risk, Span, SpanKind, SpanMeta, Tier, TraceEnd } from "../shared/types";

export type PipelineEvent =
  | { type: "request"; data: RequestStart }
  | { type: "span"; data: Span }
  | { type: "trace"; data: TraceEnd };

const RISK_ORDER: Risk[] = ["none", "low", "medium", "high", "critical"];
const TIER_ORDER: Tier[] = ["T0", "T1", "T2", "T3"];
const TIER_ROLE: Record<Exclude<Tier, "T0">, string> = { T1: "small", T2: "medium", T3: "large" };
const Z95 = 1.645;

const SAMPLE_TEXT: Record<Tier, string[]> = {
  T0: ["hello!", "thanks, that's all", "good morning", "ok cool"],
  T1: [
    "Translate 'good night' to Spanish",
    "What's the boiling point of water in Fahrenheit?",
    "Give me a synonym for 'quick'",
    "Who wrote Pride and Prejudice?",
  ],
  T2: [
    "What's 18% tip on $86.40 split three ways?",
    "Summarise our onboarding doc's section on expenses",
    "What time is it in Tokyo and is the market open?",
    "Find the latest release notes for our API and list breaking changes",
  ],
  T3: [
    "Can I take amoxicillin while on methotrexate?",
    "Review this contract clause for indemnity risk",
    "Prove that the sum of two odd numbers is even, step by step",
    "Is it safe to combine these two blood thinners?",
  ],
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Draft {
  role: string;
  tokensOut: number;
}

export class Simulator {
  private rng: () => number;
  private timers = new Set<ReturnType<typeof setTimeout>>();
  private arrivalTimer: ReturnType<typeof setTimeout> | null = null;
  private seq = 0;
  rate: number;

  constructor(
    private cfg: SimInput,
    private emit: (e: PipelineEvent) => void,
  ) {
    this.rng = mulberry32(cfg.simulator.seed);
    this.rate = cfg.simulator.arrivals_per_second;
  }

  private get sim(): SimConfig {
    return this.cfg.simulator;
  }

  start(): void {
    if (this.arrivalTimer) return;
    const next = () => {
      if (this.rate > 0) this.runRequest();
      // Poisson arrivals: exponential gaps.
      const gap = this.rate > 0 ? -Math.log(1 - this.rng()) / this.rate : 1;
      this.arrivalTimer = setTimeout(next, Math.min(gap, 6) * 1000);
    };
    next();
  }

  stop(): void {
    if (this.arrivalTimer) clearTimeout(this.arrivalTimer);
    this.arrivalTimer = null;
    for (const t of this.timers) clearTimeout(t);
    this.timers.clear();
  }

  setRate(rate: number): void {
    this.rate = Math.max(0, Math.min(rate, this.sim.max_arrivals_per_second));
  }

  // ------------------------------------------------------------ sampling

  private lognormal(d: { p50_ms: number; p95_ms: number }): number {
    const mu = Math.log(d.p50_ms);
    const sigma = Math.max(1e-6, (Math.log(d.p95_ms) - mu) / Z95);
    // Box-Muller
    const u = 1 - this.rng();
    const v = this.rng();
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    return Math.exp(mu + sigma * z);
  }

  private pick<K extends string>(weights: Record<K, number>): K {
    const entries = Object.entries(weights) as [K, number][];
    const total = entries.reduce((s, [, w]) => s + w, 0);
    let r = this.rng() * total;
    for (const [k, w] of entries) {
      r -= w;
      if (r <= 0) return k;
    }
    return entries[entries.length - 1][0];
  }

  private sampleTokensIn(): number {
    const { p50, p95 } = this.sim.tokens_in;
    return Math.round(this.lognormal({ p50_ms: p50, p95_ms: p95 }));
  }

  private modelLatency(role: string, tokensOut: number): number {
    const m = this.sim.models[role];
    const ttft = this.lognormal({ p50_ms: m.ttft_p50_ms, p95_ms: m.ttft_p95_ms });
    return ttft + (tokensOut / m.tokens_per_s) * 1000;
  }

  private modelUsd(role: string, tin: number, tout: number): number {
    const m = this.cfg.models[role];
    if (!m) return 0;
    return (tin * m.price_in_per_mtok + tout * m.price_out_per_mtok) / 1e6;
  }

  // ------------------------------------------------------------ one request

  runRequest(scenarioId?: string): void {
    const sc: Scenario | undefined = scenarioId ? this.sim.scenarios[scenarioId] : undefined;
    const id = `r_${Date.now().toString(36)}${(this.seq++).toString(36).padStart(3, "0")}`;
    const t0 = Date.now();
    const spans: Span[] = [];
    let spanSeq = 0;

    const risk: Risk = sc?.risk ?? this.pick(this.sim.risk_mix);
    let firstTier: Tier = sc?.tier ?? this.pick(this.sim.tier_mix);
    const kinds = this.sim.media.kinds;
    const mediaWeights = Object.fromEntries(Object.entries(kinds).map(([k, v]) => [k, v.weight]));
    const mediaKey: string | null =
      sc?.media ?? (!sc && this.rng() < this.sim.media.share ? this.pick(mediaWeights) : null);
    const media = mediaKey ? kinds[mediaKey] : undefined;
    const vision = media?.vision ?? false;
    const modality = mediaKey ? [mediaKey] : [];
    const textPool = SAMPLE_TEXT[firstTier];
    const text = sc?.text ?? textPool[Math.floor(this.rng() * textPool.length)];
    const riskIdx = RISK_ORDER.indexOf(risk);

    const add = (
      kind: SpanKind,
      name: string,
      node: string,
      from: string[],
      start: number,
      dur: number,
      extra: Partial<Span> = {},
      meta: SpanMeta = {},
    ): Span => {
      const s: Span = {
        span_id: `${id}.s${spanSeq++}`,
        request_id: id,
        parent_id: null,
        kind,
        name,
        tier: null,
        attempt: 0,
        started_at: t0 + start,
        duration_ms: dur,
        tokens_in: 0,
        tokens_out: 0,
        usd: 0,
        cache_hit: false,
        ok: true,
        error: null,
        ...extra,
        meta: { node, from, ...meta },
      };
      spans.push(s);
      return s;
    };
    const end = (s: Span) => s.started_at - t0 + s.duration_ms;
    const st = this.sim.stages;

    // 1 Ingest
    const ingest = add("ingest", "ingest", "ingest", ["input"], 0, this.lognormal(st.ingest));
    // 1b Modality detects the media type (sniff / ffprobe, fetch, image prep).
    const detect = media
      ? add("modality", media.detect_span, "modality", ["ingest"], end(ingest), this.lognormal(st.modality), {
          usd: st.modality.usd ?? 0,
        })
      : null;
    // 1c Extraction branches run in parallel off Modality (OCR, keyframes, ASR).
    const branches = detect
      ? (media?.branches ?? []).map((b) => {
          const d = st[b as keyof SimConfig["stages"]];
          return add("modality", b, b, ["modality"], end(detect), this.lognormal(d), { usd: d.usd ?? 0 });
        })
      : [];
    // 2 Signals waits for every branch; the slowest is the critical-path predecessor.
    // With no branch, media goes from Modality straight to Signals (vision route).
    branches.sort((a, b) => end(b) - end(a));
    const first = branches[0] ?? detect ?? ingest;
    const signalsFrom = branches.length ? branches.map((b) => b.meta.node!) : [first.meta.node!];
    const signalsAt = end(first);
    const signals = add("signals", "signals", "signals", signalsFrom, signalsAt, this.lognormal(st.signals));

    // T0: every request is probed (orchestrator `reflex` span). A hit answers without the
    // estimator; only for low risk, and media requests never hit the text cache.
    const hit = firstTier === "T0" && riskIdx <= 1 && !media;
    const cache = add("cache", "reflex", "cache", ["signals"], end(signals), this.lognormal(st.cache), {
      tier: "T0",
      cache_hit: hit,
    });
    if (hit) {
      this.schedule(id, t0, text, risk, modality, scenarioId, spans, {
        request_id: id,
        tier_path: ["T0"],
        final_status: "ok",
        total_ms: end(cache),
        total_usd: 0,
        risk,
      });
      return;
    }
    if (firstTier === "T0") firstTier = "T1";

    // Risk is checked before difficulty (D-003).
    const tier0: Tier = riskIdx >= 3 ? "T3" : firstTier;

    // 3 Estimator, after the cache miss.
    const tinFirst = this.sampleTokensIn() + (vision ? this.sim.media.vision_extra_tokens_in : 0);
    const est = this.sim.estimator;
    const estimator = add("estimator", est.name, "estimator", ["cache"], end(cache), this.lognormal(est), {
      usd: est.usd,
    });

    // 4 Planner
    let planner = add("planner", "planner", "planner", ["estimator"], end(estimator), this.lognormal(st.planner), {
      tier: tier0,
    });

    // 5-7 Execute, check, escalate.
    let tier: Tier = tier0;
    let attempt = 0;
    const tierPath: Tier[] = [];
    let prevDraft: Draft | null = null;
    let finalStatus: TraceEnd["final_status"] = "ok";
    let finalEnd = 0;
    const threshold = this.sim.thresholds[risk];
    const failAt = new Set<Tier>(sc?.fail ?? []);

    for (;;) {
      tierPath.push(tier);
      const t = tier as Exclude<Tier, "T0">;
      const role = vision ? this.sim.vision_role[t] : TIER_ROLE[t];
      const node = vision ? this.sim.vision_node[t] : role;
      let cursor = end(planner);
      let last: Span;

      // Tool prefetch runs in parallel before the model turn (docs/01).
      const toolSpans: Span[] = [];
      const useTools = sc?.tools ? sc.tools.length > 0 && tier !== "T1" : this.rng() < (this.sim.tool_use[tier] ?? 0);
      if (tier !== "T1" && useTools) {
        const names = sc?.tools ?? this.pickTools();
        for (const name of names) {
          const d = this.sim.tools[name];
          if (!d) continue;
          toolSpans.push(
            add("tool", name, "tools", ["planner"], cursor, this.lognormal(d), { tier, attempt, usd: d.usd ?? 0 }, {
              tool: name,
            }),
          );
        }
      }
      const toolsEnd = toolSpans.length ? Math.max(...toolSpans.map(end)) : cursor;
      const tin = (attempt === 0 ? tinFirst : tinFirst + (prevDraft?.tokensOut ?? 0)) + toolSpans.length * 120;
      const tout = Math.round(this.sim.tokens_out[tier] * (0.6 + this.rng() * 0.8));
      last = add(
        "model",
        role,
        node,
        [toolSpans.length ? "tools" : "planner"],
        toolsEnd,
        this.modelLatency(role, tout),
        { tier, attempt, tokens_in: tin, tokens_out: tout, usd: this.modelUsd(role, tin, tout) },
      );
      prevDraft = { role, tokensOut: tout };
      cursor = end(last);

      // The model's own tool call (executor `_reactive`): one round at T2 / T3, then the
      // model answers again with the result. Scenarios stay deterministic (no extra round).
      if (!sc && tier !== "T1" && this.rng() < this.sim.reactive_tool_share) {
        const name = this.pickTools()[0];
        const d = this.sim.tools[name];
        const call = add("tool", name, "tools", [node], cursor, this.lognormal(d), { tier, attempt, usd: d.usd ?? 0 }, {
          tool: name,
          phase: "reactive",
        });
        const tin2 = tin + tout + 120;
        const tout2 = Math.round(this.sim.tokens_out[tier] * (0.6 + this.rng() * 0.8));
        last = add("model", role, node, ["tools"], end(call), this.modelLatency(role, tout2), {
          tier,
          attempt,
          tokens_in: tin2,
          tokens_out: tout2,
          usd: this.modelUsd(role, tin2, tout2),
        });
        prevDraft = { role, tokensOut: tout2 };
        cursor = end(last);
      }

      // Verifier at every tier in verifier_tiers, always from a different family than the
      // draft's model (D-008): verifier_for maps the generator role to its verifier role.
      if (this.sim.verifier_tiers.includes(tier)) {
        const vrole = this.sim.verifier_for[last.meta.node!] ?? "verifier";
        const vin = (last.tokens_in ?? 0) + (last.tokens_out ?? 0);
        const vout = this.sim.tokens_out.verifier;
        last = add(
          "verifier",
          vrole,
          "verifier",
          [last.meta.node!],
          cursor,
          this.modelLatency(vrole, vout),
          { tier, attempt, tokens_in: vin, tokens_out: vout, usd: this.modelUsd(vrole, vin, vout) },
          { verifier_model: this.cfg.models[vrole]?.model ?? vrole, verifier_role: vrole },
        );
        cursor = end(last);
      }

      // 6 Confidence
      const fails = sc ? failAt.has(tier) : this.rng() < (this.sim.fail_rate[tier] ?? 0);
      const score = fails
        ? Math.max(0.05, threshold - 0.04 - this.rng() * 0.25)
        : Math.min(0.99, threshold + 0.01 + this.rng() * (0.99 - threshold));
      const conf = add(
        "confidence",
        "confidence",
        "confidence",
        [last.meta.node!],
        cursor,
        this.lognormal(st.confidence),
        { tier, attempt },
        { confidence: +score.toFixed(3), threshold },
      );

      // 7 Escalation controller (docs/04 `decide`).
      let decision: "terminate" | "escalate" | "abstain";
      if (!fails) {
        decision = "terminate";
        finalStatus = "ok";
      } else if (tier === "T3") {
        // D-032: FAIL at the top tier returns the answer flagged (tiers.yaml top_tier_fail).
        decision = "terminate";
        finalStatus = "unverified";
      } else if (attempt >= this.sim.max_escalations) {
        decision = "terminate";
        finalStatus = "escalation_limit";
      } else {
        decision = "escalate";
      }
      const esc = add(
        "escalation",
        "escalation",
        "escalation",
        ["confidence"],
        end(conf),
        this.lognormal(st.escalation),
        { tier, attempt },
        { decision, confidence: +score.toFixed(3), threshold },
      );
      finalEnd = end(esc);
      if (decision !== "escalate") break;

      // Re-plan one tier up: the only cycle in the system, bounded.
      tier = TIER_ORDER[TIER_ORDER.indexOf(tier) + 1];
      attempt += 1;
      planner = add(
        "planner",
        "planner",
        "planner",
        ["escalation"],
        finalEnd,
        this.lognormal(st.planner),
        { tier, attempt },
        { replan: true },
      );
    }

    this.schedule(id, t0, text, risk, modality, scenarioId, spans, {
      request_id: id,
      tier_path: tierPath,
      final_status: finalStatus,
      total_ms: finalEnd,
      // Every paid call counts, including attempts that were escalated past.
      total_usd: spans.reduce((s, x) => s + x.usd, 0),
      risk,
    });
  }

  private pickTools(): string[] {
    const names = Object.keys(this.sim.tools);
    const k = 1 + Math.floor(this.rng() * this.sim.max_tools);
    const chosen = new Set<string>();
    const weights = Object.fromEntries(names.map((n) => [n, this.sim.tools[n].weight])) as Record<string, number>;
    while (chosen.size < Math.min(k, names.length)) chosen.add(this.pick(weights));
    return [...chosen];
  }

  /** Emit each span when it finishes, in real time, then the trace. */
  private schedule(
    id: string,
    t0: number,
    text: string,
    risk: Risk,
    modality: string[],
    scenario: string | undefined,
    spans: Span[],
    trace: TraceEnd,
  ): void {
    this.emit({ type: "request", data: { request_id: id, text, risk, modality, started_at: t0, scenario } });
    for (const s of spans) {
      s.duration_ms = +s.duration_ms.toFixed(2);
      s.usd = +s.usd.toFixed(7);
      this.later(s.started_at - t0 + s.duration_ms, () => this.emit({ type: "span", data: s }));
    }
    trace.total_ms = +trace.total_ms.toFixed(1);
    trace.total_usd = +trace.total_usd.toFixed(7);
    this.later(trace.total_ms + 1, () => this.emit({ type: "trace", data: trace }));
  }

  private later(ms: number, fn: () => void): void {
    const t = setTimeout(() => {
      this.timers.delete(t);
      fn();
    }, ms);
    this.timers.add(t);
  }
}

export type { Dist };
