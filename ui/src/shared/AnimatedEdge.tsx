// Edge used by both DAGs: weighted stroke, flowing dashes while busy, glowing
// particles with comet trails, and a latency/cost label.
import { memo, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { EdgeLabelRenderer, getBezierPath, type Edge, type EdgeProps } from "@xyflow/react";
import { useClock } from "./clock";
import type { Particle, ParticleStore } from "./particles";

/** spec = dashed (training: tuning feeds settings); call = a model's own tool call, dotted. */
export type EdgeVariant = "main" | "spec" | "call" | "back" | "exit";

export type AnimEdgeData = {
  variant: EdgeVariant;
  /** Route through a horizontal lane at this y instead of a bezier. */
  lane?: number;
  weight: number;
  showLabel: boolean;
  label?: ReactNode;
  highlighted?: boolean;
  dimmed?: boolean;
  particles: ParticleStore;
};

export type AnimEdgeType = Edge<AnimEdgeData, "anim">;

const TRAIL = [0.035, 0.07, 0.105];

function roundedPolyline(pts: [number, number][], r: number): string {
  let d = `M ${pts[0][0]} ${pts[0][1]}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [px, py] = pts[i - 1];
    const [x, y] = pts[i];
    const [nx, ny] = pts[i + 1];
    const inLen = Math.hypot(x - px, y - py);
    const outLen = Math.hypot(nx - x, ny - y);
    const rr = Math.min(r, inLen / 2, outLen / 2);
    const ax = x - ((x - px) / (inLen || 1)) * rr;
    const ay = y - ((y - py) / (inLen || 1)) * rr;
    const bx = x + ((nx - x) / (outLen || 1)) * rr;
    const by = y + ((ny - y) / (outLen || 1)) * rr;
    d += ` L ${ax} ${ay} Q ${x} ${y} ${bx} ${by}`;
  }
  const last = pts[pts.length - 1];
  return d + ` L ${last[0]} ${last[1]}`;
}

function buildPath(sx: number, sy: number, tx: number, ty: number, lane?: number) {
  if (lane === undefined) {
    const [d, lx, ly] = getBezierPath({ sourceX: sx, sourceY: sy, targetX: tx, targetY: ty, curvature: 0.35 });
    return { d, lx, ly };
  }
  const out = 36;
  const pts: [number, number][] = [
    [sx, sy],
    [sx + out, sy],
    [sx + out, lane],
    [tx - out, lane],
    [tx - out, ty],
    [tx, ty],
  ];
  return { d: roundedPolyline(pts, 22), lx: (sx + tx) / 2, ly: lane };
}

const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function ParticleDot({ p, path, len, vt }: { p: Particle; path: SVGPathElement; len: number; vt: number }) {
  const prog = ease(Math.min(1, Math.max(0, (vt - p.t0) / p.dur)));
  const head = path.getPointAtLength(prog * len);
  const fade = p.variant === "discarded" ? 1 - prog * 0.85 : 1;
  const r = p.variant === "exit" ? 6 : 5;
  return (
    <g opacity={fade} pointerEvents="none">
      {TRAIL.map((back, i) => {
        const tp = Math.max(0, prog - back);
        const pt = path.getPointAtLength(tp * len);
        return (
          <circle key={i} cx={pt.x} cy={pt.y} r={r * (0.8 - i * 0.2)} style={{ fill: p.color }} opacity={0.45 - i * 0.12} />
        );
      })}
      <circle cx={head.x} cy={head.y} r={r * 2.6} style={{ fill: p.color }} opacity={0.18} />
      <circle cx={head.x} cy={head.y} r={r} style={{ fill: p.color, stroke: "var(--particle-core)" }} strokeWidth={1.5} />
    </g>
  );
}

function AnimatedEdgeImpl({ id, sourceX, sourceY, targetX, targetY, data }: EdgeProps<AnimEdgeType>) {
  const vt = useClock();
  const pathRef = useRef<SVGPathElement>(null);
  const [len, setLen] = useState(0);
  const { d, lx, ly } = useMemo(
    () => buildPath(sourceX, sourceY, targetX, targetY, data?.lane),
    [sourceX, sourceY, targetX, targetY, data?.lane],
  );
  useLayoutEffect(() => {
    if (pathRef.current) setLen(pathRef.current.getTotalLength());
  }, [d]);

  if (!data) return null;
  const parts = data.particles.active(id, vt);
  const busy = parts.length > 0;
  const w = data.weight;
  const cls = `edge edge-${data.variant}${busy ? " is-busy" : ""}${data.highlighted ? " is-hl" : ""}${
    data.dimmed ? " is-dim" : ""
  }`;

  return (
    <g className={cls}>
      <path ref={pathRef} d={d} className="edge-track" />
      <path d={d} className="edge-weight" style={{ strokeWidth: 1.4 + w * 7, opacity: 0.22 + w * 0.7 }} />
      {busy && <path d={d} className="edge-flow" style={{ stroke: parts[parts.length - 1].color }} />}
      {pathRef.current && len > 0 && parts.map((p) => <ParticleDot key={p.id} p={p} path={pathRef.current!} len={len} vt={vt} />)}
      <path d={d} className="edge-hit" />
      {data.showLabel && data.label && (
        <EdgeLabelRenderer>
          <div
            className={`edge-label nodrag nopan${busy ? " is-busy" : ""}${data.highlighted ? " is-hl" : ""}`}
            style={{ transform: `translate(-50%, -50%) translate(${lx}px, ${ly}px)` }}
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </g>
  );
}

export const AnimatedEdge = memo(AnimatedEdgeImpl);
