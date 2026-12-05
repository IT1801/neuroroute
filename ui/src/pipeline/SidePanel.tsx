import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { clock, useClockSettings } from "../shared/clock";
import { fmtInt, fmtMs, fmtPct, fmtUsd } from "../shared/stats";
import type { Tier } from "../shared/types";
import { pipeline, usePipeline, type FeedItem } from "./liveStore";
import { EDGES, NODES } from "./topology";

const SPEEDS = [0.25, 0.5, 1, 2, 4];

function Controls() {
  const s = usePipeline();
  const { speed, paused } = useClockSettings();
  const h = s.hello;
  const [rate, setRate] = useState<number | null>(null);
  const shownRate = rate ?? h?.arrivals_per_second ?? 0;
  const sim = h?.source === "simulated";

  const postRate = (v: number) => {
    setRate(v);
    void fetch(`/api/sim/rate?value=${v}`, { method: "POST" });
  };

  // Pause, speed, arrivals and the estimator note only matter for the simulation; they are
  // hidden in Live (user decision 2026-12-06, D-027).
  if (!sim) return null;

  return (
    <div className="card controls">
      <div className="ctl-row">
        <button className="btn btn-primary" onClick={() => clock.setPaused(!paused)} aria-label={paused ? "Play" : "Pause"}>
          {paused ? "▶ Play" : "❚❚ Pause"}
        </button>
        <div className="seg" role="group" aria-label="Animation speed">
          {SPEEDS.map((v) => (
            <button key={v} className={v === speed ? "on" : ""} onClick={() => clock.setSpeed(v)}>
              {v}×
            </button>
          ))}
        </div>
      </div>
      {(
        <>
          <label className="ctl-label">
            Arrivals <b>{shownRate.toFixed(1)} req/s</b>
            <input
              type="range"
              min={0}
              max={h?.max_arrivals_per_second ?? 6}
              step={0.1}
              value={shownRate}
              onChange={(e) => postRate(Number(e.target.value))}
            />
          </label>
          <div className="ctl-label">Inject a request</div>
          <div className="scenarios">
            {h?.scenarios.map((sc) => (
              <button
                key={sc.id}
                className="btn btn-ghost"
                onClick={() => void fetch(`/api/sim/inject?scenario=${sc.id}`, { method: "POST" })}
              >
                {sc.label}
              </button>
            ))}
          </div>
        </>
      )}
      {h?.estimator_measured && (
        <p className="fineprint">
          Estimator latency is <b>measured</b> (run <code>{h.estimator_measured}</code>).
        </p>
      )}
    </div>
  );
}

const STATUS_ICON: Record<string, string> = {
  ok: "✓",
  running: "…",
  low_confidence: "⦸",
  escalation_limit: "⚠",
  budget_exhausted: "⚠",
  no_improvement: "⚠",
};

function TierPath({ path }: { path: Tier[] }) {
  if (!path.length) return <span className="tp-empty">routing…</span>;
  return (
    <span className="tierpath">
      {path.map((t, i) => (
        <span key={i}>
          {i > 0 && <span className="tp-arrow">→</span>}
          <span className="tier-chip" style={{ background: `var(--tier-${t})` }}>
            {t}
          </span>
        </span>
      ))}
    </span>
  );
}

function Feed() {
  const s = usePipeline();
  const selected = s.selectedReq ?? s.latestFinished()?.id;
  return (
    <div className="feed">
      <AnimatePresence initial={false}>
        {s.feed.map((f: FeedItem) => (
          <motion.button
            layout
            key={f.id}
            className={`feed-item status-${f.status}${f.id === selected ? " is-sel" : ""}`}
            initial={{ opacity: 0, x: 40, scale: 0.96 }}
            animate={{ opacity: 1, x: 0, scale: 1 }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ type: "spring", stiffness: 260, damping: 26 }}
            onClick={() => pipeline.selectReq(f.id)}
          >
            <div className="fi-top">
              <span className={`fi-status st-${f.status}`} title={f.status}>
                {STATUS_ICON[f.status] ?? "•"}
              </span>
              <span className="fi-text">{f.text || f.id}</span>
            </div>
            <div className="fi-bottom">
              <TierPath path={f.tierPath} />
              <span className="fi-num">{fmtMs(f.ms)}</span>
              <span className="fi-num">{fmtUsd(f.usd)}</span>
              {f.risk && f.risk !== "none" && <span className={`risk risk-${f.risk}`}>{f.risk}</span>}
            </div>
          </motion.button>
        ))}
      </AnimatePresence>
      {!s.feed.length && <p className="empty">Waiting for the first request…</p>}
    </div>
  );
}

function Priority() {
  const s = usePipeline();
  const { list } = s.weights();
  const h = s.hello;
  return (
    <div className="priority">
      <p className="fineprint">
        weight = {h?.weights.w_traffic} × traffic + {h?.weights.w_cost} × cost share + {h?.weights.w_risk} × criticality
      </p>
      <div className="prio-legend">
        <span>
          <i style={{ background: "var(--series-1)" }} /> traffic
        </span>
        <span>
          <i style={{ background: "var(--series-2)" }} /> cost
        </span>
        <span>
          <i style={{ background: "var(--series-3)" }} /> criticality
        </span>
      </div>
      {list.map((w, i) => {
        const tW = (h?.weights.w_traffic ?? 0) * w.traffic;
        const cW = (h?.weights.w_cost ?? 0) * w.cost;
        const rW = (h?.weights.w_risk ?? 0) * w.risk;
        return (
          <motion.button
            layout
            key={w.id}
            className={`prio-row${s.selected?.id === w.id ? " is-sel" : ""}`}
            onClick={() => pipeline.select({ type: "edge", id: w.id })}
            transition={{ type: "spring", stiffness: 300, damping: 30 }}
          >
            <span className="prio-rank">{i + 1}</span>
            <span className="prio-name">{w.id.replace("->", " → ")}</span>
            <span className="prio-bar" title={`traffic ${fmtPct(w.traffic)} · cost ${fmtPct(w.cost)} · crit ${w.risk}`}>
              <motion.i style={{ background: "var(--series-1)" }} animate={{ width: `${tW * 100}%` }} />
              <motion.i style={{ background: "var(--series-2)" }} animate={{ width: `${cW * 100}%` }} />
              <motion.i style={{ background: "var(--series-3)" }} animate={{ width: `${rW * 100}%` }} />
            </span>
            <span className="prio-w">{w.weight.toFixed(2)}</span>
          </motion.button>
        );
      })}
    </div>
  );
}

function Sparkline({ values }: { values: readonly number[] }) {
  if (values.length < 2) return <div className="spark-empty">not enough samples yet</div>;
  const v = values.slice(-80);
  const max = Math.max(...v);
  const min = Math.min(...v);
  const W = 280;
  const H = 56;
  const pts = v.map((x, i) => `${(i / (v.length - 1)) * W},${H - 4 - ((x - min) / (max - min || 1)) * (H - 8)}`);
  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="latency, last samples">
      <polyline points={pts.join(" ")} fill="none" stroke="var(--series-1)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Inspector() {
  const s = usePipeline();
  const sel = s.selected;
  if (!sel) return <p className="empty">Click an edge or a node in the graph.</p>;
  const agg = sel.type === "edge" ? s.edges.get(sel.id) : s.nodes.get(sel.id);
  const w = sel.type === "edge" ? s.weights().map.get(sel.id) : undefined;
  const title =
    sel.type === "edge"
      ? (() => {
          const e = EDGES.find((x) => x.id === sel.id);
          const f = NODES.find((n) => n.id === e?.from)?.label;
          const t = NODES.find((n) => n.id === e?.to)?.label;
          return `${f} → ${t}`;
        })()
      : NODES.find((n) => n.id === sel.id)?.label;
  return (
    <div className="inspector">
      <h3>{title}</h3>
      <div className="insp-grid">
        <div>
          <span>traversals</span>
          <b>{fmtInt(agg?.count ?? 0)}</b>
        </div>
        <div>
          <span>p50</span>
          <b>{fmtMs(agg?.lat.pct(50))}</b>
        </div>
        <div>
          <span>p95</span>
          <b>{fmtMs(agg?.lat.pct(95))}</b>
        </div>
        <div>
          <span>avg cost</span>
          <b>{fmtUsd(agg && agg.count ? agg.usd / agg.count : null)}</b>
        </div>
        <div>
          <span>total cost</span>
          <b>{fmtUsd(agg?.usd ?? 0)}</b>
        </div>
        {w && (
          <div>
            <span>weight</span>
            <b>{w.weight.toFixed(2)}</b>
          </div>
        )}
      </div>
      <div className="ctl-label">Latency, last {Math.min(80, agg?.lat.length ?? 0)} samples</div>
      <Sparkline values={agg?.lat.values ?? []} />
      {w && (
        <p className="fineprint">
          traffic {fmtPct(w.traffic, 1)} · cost share {fmtPct(w.cost, 1)} · criticality {w.risk}
        </p>
      )}
    </div>
  );
}

const TABS = ["Requests", "Priority", "Inspect"] as const;

export function SidePanel() {
  const s = usePipeline();
  const [tab, setTab] = useState<(typeof TABS)[number]>("Requests");
  const selKey = s.selected ? `${s.selected.type}:${s.selected.id}` : null;
  // Clicking something in the graph opens the inspector.
  useEffect(() => {
    if (selKey) setTab("Inspect");
  }, [selKey]);
  const active = tab;
  return (
    <aside className="side">
      <Controls />
      <div className="card side-tabs">
        <div className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t} role="tab" aria-selected={active === t} className={active === t ? "on" : ""} onClick={() => setTab(t)}>
              {t}
              {t === "Inspect" && s.selected && <span className="dot" />}
            </button>
          ))}
        </div>
        <div className="tab-body">
          {active === "Requests" && <Feed />}
          {active === "Priority" && <Priority />}
          {active === "Inspect" && <Inspector />}
        </div>
      </div>
    </aside>
  );
}
