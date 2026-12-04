// Router AUC across train_lgbm runs: two series (small/medium head), one axis.
import { useState } from "react";
import type { TrainingRun } from "../shared/types";

const W = 520;
const H = 190;
const PAD = { l: 44, r: 92, t: 14, b: 30 };

const SERIES = [
  { key: "AUC small", name: "small_suffices", color: "var(--series-1)" },
  { key: "AUC medium", name: "medium_suffices", color: "var(--series-2)" },
] as const;

export function AucChart({ runs }: { runs: TrainingRun[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const pts = runs.filter((r) => r.script === "train_lgbm" && r.metrics.some((m) => m.label === "AUC small"));
  if (pts.length < 2) return <p className="empty">Router AUC appears after two train_lgbm runs.</p>;

  const val = (r: TrainingRun, k: string) => r.metrics.find((m) => m.label === k)?.value ?? null;
  const all = pts.flatMap((r) => SERIES.map((s) => val(r, s.key))).filter((v): v is number => v != null);
  const lo = Math.floor((Math.min(...all) - 0.005) * 100) / 100;
  const hi = Math.ceil((Math.max(...all) + 0.005) * 100) / 100;
  const x = (i: number) => PAD.l + (i / (pts.length - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo || 1)) * (H - PAD.t - PAD.b);
  const yTicks = [lo, (lo + hi) / 2, hi];
  const short = (id: string) => id.replace(/^sprout-lgbm-/, "").replace(/-\d{8}T\d{6}Z$/, "");

  return (
    <div className="chart">
      <div className="chart-title">
        Router AUC per train_lgbm run <span className="fineprint">(eval split, calibrated)</span>
      </div>
      <div className="chart-legend">
        {SERIES.map((s) => (
          <span key={s.key}>
            <i style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="Router AUC per run" onMouseLeave={() => setHover(null)}>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="grid-line" />
            <text x={PAD.l - 8} y={y(t)} className="axis-text" textAnchor="end" dominantBaseline="middle">
              {t.toFixed(3)}
            </text>
          </g>
        ))}
        {pts.map((r, i) => (
          <text key={r.run_id} x={x(i)} y={H - 10} className="axis-text" textAnchor="middle">
            {short(r.run_id)}
          </text>
        ))}
        {SERIES.map((s) => {
          const d = pts
            .map((r, i) => {
              const v = val(r, s.key);
              return v == null ? null : `${x(i)},${y(v)}`;
            })
            .filter(Boolean)
            .join(" L ");
          const lastV = val(pts[pts.length - 1], s.key);
          return (
            <g key={s.key}>
              <path key={d} d={`M ${d}`} fill="none" style={{ stroke: s.color }} strokeWidth={2} pathLength={1} className="draw-line" />
              {pts.map((r, i) => {
                const v = val(r, s.key);
                return v == null ? null : (
                  <circle key={i} cx={x(i)} cy={y(v)} r={hover === i ? 5 : 4} style={{ fill: s.color, stroke: "var(--surface-1)" }} strokeWidth={2} />
                );
              })}
              {lastV != null && (
                <text x={x(pts.length - 1) + 10} y={y(lastV)} className="direct-label" dominantBaseline="middle">
                  {s.name.replace("_suffices", "")} {lastV.toFixed(3)}
                </text>
              )}
            </g>
          );
        })}
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={PAD.t} y2={H - PAD.b} className="crosshair" />}
        {pts.map((r, i) => (
          <rect
            key={r.run_id}
            x={x(i) - (W - PAD.l - PAD.r) / (pts.length - 1) / 2}
            y={0}
            width={(W - PAD.l - PAD.r) / (pts.length - 1)}
            height={H}
            fill="transparent"
            onMouseEnter={() => setHover(i)}
          />
        ))}
      </svg>
      {hover != null && (
        <div className="tooltip" style={{ left: `${(x(hover) / W) * 100}%` }}>
          <b>{short(pts[hover].run_id)}</b>
          {SERIES.map((s) => (
            <div key={s.key}>
              <i style={{ background: s.color }} /> {s.name}: {val(pts[hover], s.key)?.toFixed(4) ?? "–"}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
