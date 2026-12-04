// Particles travelling along edges, and flashes on nodes, scheduled in clock vt.

export type ParticleVariant = "normal" | "discarded" | "back" | "exit";

export interface Particle {
  id: number;
  edge: string;
  t0: number;
  dur: number;
  color: string;
  variant: ParticleVariant;
  label?: string;
}

/** Above this many live particles, new work updates stats but is not animated. */
export const MAX_PARTICLES = 160;

export class ParticleStore {
  private byEdge = new Map<string, Particle[]>();
  private seq = 0;
  private count = 0;

  add(p: Omit<Particle, "id">): void {
    const list = this.byEdge.get(p.edge) ?? [];
    list.push({ ...p, id: this.seq++ });
    this.byEdge.set(p.edge, list);
    this.count++;
  }

  /** Particles on `edge` at time vt. Prunes finished ones as a side effect. */
  active(edge: string, vt: number): Particle[] {
    const list = this.byEdge.get(edge);
    if (!list?.length) return [];
    const keep: Particle[] = [];
    const out: Particle[] = [];
    for (const p of list) {
      if (vt > p.t0 + p.dur) {
        this.count--;
        continue;
      }
      keep.push(p);
      if (vt >= p.t0) out.push(p);
    }
    this.byEdge.set(edge, keep);
    return out;
  }

  get size(): number {
    return this.count;
  }

  clear(): void {
    this.byEdge.clear();
    this.count = 0;
  }
}

export interface Flash {
  at: number;
  color: string;
  key: number;
}

export class FlashStore {
  private map = new Map<string, Flash[]>();
  private seq = 0;

  add(target: string, at: number, color: string): void {
    const list = this.map.get(target) ?? [];
    list.push({ at, color, key: this.seq++ });
    if (list.length > 12) list.shift();
    this.map.set(target, list);
  }

  /** Most recent flash that has started and is within `window` ms. */
  latest(target: string, vt: number, window = 900): Flash | null {
    const list = this.map.get(target);
    if (!list) return null;
    for (let i = list.length - 1; i >= 0; i--) {
      const f = list[i];
      if (f.at <= vt && vt - f.at <= window) return f;
    }
    return null;
  }

  clear(): void {
    this.map.clear();
  }
}
