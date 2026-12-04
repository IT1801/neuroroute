// Training state: latest snapshot from runs/, a replay cursor, and run animations.
import { useSyncExternalStore } from "react";
import { clock } from "../shared/clock";
import { FlashStore, ParticleStore } from "../shared/particles";
import type { TrainingRun, TrainingScript, TrainingSnapshot } from "../shared/types";
import { RUN_PATH, T_EDGES } from "./topology";

const HOP_MS = 650;
const RUN_COLOR = "var(--series-1)";
const NEW_RUN_COLOR = "var(--status-good)";

export interface TEdgeWeight {
  id: string;
  weight: number;
  traffic: number;
  cost: number;
  risk: number;
}

class TrainingStore {
  snap: TrainingSnapshot | null = null;
  connected = false;
  /** Index into snap.runs shown as "now"; null = latest (live). */
  cursor: number | null = null;
  toast: { text: string; at: number } | null = null;
  particles = new ParticleStore();
  flashes = new FlashStore();

  private known = new Set<string>();
  private version = 0;
  private listeners = new Set<() => void>();
  private es: EventSource | null = null;

  subscribe = (l: () => void) => {
    this.listeners.add(l);
    return () => {
      this.listeners.delete(l);
    };
  };
  getVersion = () => this.version;
  private notify() {
    this.version++;
    this.listeners.forEach((l) => l());
  }

  connect() {
    if (this.es) return;
    const es = new EventSource("/api/stream/training");
    this.es = es;
    es.addEventListener("snapshot", (ev) => {
      const snap: TrainingSnapshot = JSON.parse((ev as MessageEvent).data);
      const first = this.snap === null;
      const fresh = snap.runs.filter((r) => !this.known.has(r.run_id));
      snap.runs.forEach((r) => this.known.add(r.run_id));
      this.snap = snap;
      this.connected = true;
      if (!first) {
        for (const r of fresh) this.animateRun(r, NEW_RUN_COLOR);
        if (fresh.length) this.toast = { text: `New run: ${fresh[fresh.length - 1].run_id}`, at: Date.now() };
      }
      this.notify();
    });
    es.onerror = () => {
      this.connected = false;
      this.notify();
    };
  }

  /** Runs visible at the cursor (all of them when live). */
  visibleRuns(): TrainingRun[] {
    const runs = this.snap?.runs ?? [];
    return this.cursor == null ? runs : runs.slice(0, this.cursor + 1);
  }

  latestBy(script: TrainingScript): TrainingRun | undefined {
    const runs = this.visibleRuns();
    for (let i = runs.length - 1; i >= 0; i--) if (runs[i].script === script) return runs[i];
    return undefined;
  }

  countBy(script: TrainingScript): number {
    return this.visibleRuns().filter((r) => r.script === script).length;
  }

  setCursor(i: number | null) {
    this.cursor = i;
    this.notify();
  }

  /** Particles hop along the run's path, level by level. */
  animateRun(run: TrainingRun, color = RUN_COLOR) {
    const path = RUN_PATH[run.script];
    const arrive = new Map<string, number>();
    const start = clock.vt;
    for (const id of path) {
      const edge = T_EDGES.find((x) => x.id === id);
      if (!edge) continue;
      const t0 = arrive.get(edge.from) ?? start;
      this.particles.add({ edge: id, t0, dur: HOP_MS, color, variant: "normal" });
      const at = t0 + HOP_MS;
      arrive.set(edge.to, Math.max(arrive.get(edge.to) ?? 0, at));
      this.flashes.add(edge.to, at, color);
    }
    if (!path.length) this.flashes.add(run.script, start, color);
  }

  /** Same formula as the pipeline: traffic = runs over edge, cost = wall-clock share. */
  weights(): Map<string, TEdgeWeight> {
    const runs = this.visibleRuns();
    const w = this.snap?.weights;
    const traversed = new Map<string, number>();
    const seconds = new Map<string, number>();
    let totalSeconds = 0;
    for (const r of runs) {
      for (const id of RUN_PATH[r.script]) traversed.set(id, (traversed.get(id) ?? 0) + 1);
      const s = r.total_seconds ?? 0;
      totalSeconds += s;
      for (const ed of T_EDGES.filter((x) => x.to === r.script)) seconds.set(ed.id, (seconds.get(ed.id) ?? 0) + s);
    }
    const out = new Map<string, TEdgeWeight>();
    for (const ed of T_EDGES) {
      const traffic = runs.length ? (traversed.get(ed.id) ?? 0) / runs.length : 0;
      const cost = totalSeconds ? (seconds.get(ed.id) ?? 0) / totalSeconds : 0;
      const risk = w?.criticality[ed.id] ?? 0;
      const weight = Math.min(1, (w?.w_traffic ?? 0) * traffic + (w?.w_cost ?? 0) * cost + (w?.w_risk ?? 0) * risk);
      out.set(ed.id, { id: ed.id, weight, traffic, cost, risk });
    }
    return out;
  }
}

export const training = new TrainingStore();

export function useTraining(): TrainingStore {
  useSyncExternalStore(training.subscribe, training.getVersion);
  return training;
}
