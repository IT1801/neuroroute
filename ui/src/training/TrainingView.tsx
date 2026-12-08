import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Background, Controls, ReactFlow } from "@xyflow/react";
import { AnimatedEdge, type AnimEdgeType } from "../shared/AnimatedEdge";
import { AutoFit } from "../shared/AutoFit";
import { clock, useClockSettings } from "../shared/clock";
import { fmtSeconds, fmtUsd } from "../shared/stats";
import type { TrainingRun } from "../shared/types";
import { AucChart } from "./AucChart";
import { fmtMetric, TrainingNode, type TrainingNodeType } from "./TrainingNode";
import { T_EDGES, T_NODES } from "./topology";
import { training, useTraining } from "./trainingStore";

const nodeTypes = { tnode: TrainingNode };
const edgeTypes = { anim: AnimatedEdge };
const STEP_MS = 1900;
const TOAST_MS = 5000;

function shortRun(id: string) {
  return id.replace(/-\d{8}T\d{6}Z$/, "");
}

function Timeline({ runs, cursor, playing, onPlay, onPick }: {
  runs: TrainingRun[];
  cursor: number | null;
  playing: boolean;
  onPlay: () => void;
  onPick: (i: number | null) => void;
}) {
  if (!runs.length) return null;
  const t0 = runs[0].ts;
  const t1 = runs[runs.length - 1].ts;
  const pos = (ts: number) => (t1 > t0 ? (ts - t0) / (t1 - t0) : 0.5);
  const cur = cursor ?? runs.length - 1;
  return (
    <div className="timeline card">
      <div className="tl-head">
        <button className="btn btn-primary" onClick={onPlay}>
          {playing ? "❚❚ Pause replay" : "▶ Replay history"}
        </button>
        <button className={`btn btn-ghost${cursor == null ? " on" : ""}`} onClick={() => onPick(null)}>
          ● Live
        </button>
        <span className="tl-now">
          {cursor == null ? "showing all runs" : `run ${cur + 1}/${runs.length}: `}
          {cursor != null && <b className="mono">{shortRun(runs[cur].run_id)}</b>}
        </span>
      </div>
      <div className="tl-track">
        <motion.div className="tl-progress" animate={{ width: `${pos(runs[cur].ts) * 100}%` }} transition={{ type: "spring", stiffness: 90, damping: 18 }} />
        {runs.map((r, i) => (
          <button
            key={r.run_id}
            className={`tl-dot${i <= cur ? " past" : ""}${i === cur ? " now" : ""}`}
            style={{ left: `${pos(r.ts) * 100}%` }}
            onClick={() => onPick(i)}
            title={`${r.run_id}\n${r.script} · ${fmtSeconds(r.total_seconds)}`}
            aria-label={r.run_id}
          />
        ))}
      </div>
      <div className="tl-axis">
        <span>{new Date(t0).toLocaleString()}</span>
        <span>{new Date(t1).toLocaleString()}</span>
      </div>
    </div>
  );
}

function RunCard({ run }: { run: TrainingRun | undefined }) {
  if (!run) return <p className="empty">No runs found in runs/.</p>;
  return (
    <motion.div key={run.run_id} className="runcard" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
      <div className="rc-script mono">{run.script}</div>
      <div className="rc-id mono">{run.run_id}</div>
      <div className="insp-grid">
        <div>
          <span>wall time</span>
          <b>{fmtSeconds(run.total_seconds)}</b>
        </div>
        <div>
          <span>API cost</span>
          <b>{fmtUsd(run.usd)}</b>
        </div>
        {run.rows?.train != null && (
          <div>
            <span>train rows</span>
            <b>{run.rows.train.toLocaleString()}</b>
          </div>
        )}
        {run.metrics.map((m) => (
          <div key={m.label}>
            <span>{m.label}</span>
            <b>{fmtMetric(m)(m.value)}</b>
          </div>
        ))}
      </div>
      {run.stub && <p className="fineprint">Stub run: answers were simulated, not real model calls.</p>}
    </motion.div>
  );
}

export function TrainingView({ onOpenPipeline }: { onOpenPipeline: () => void }) {
  const s = useTraining();
  const { speed } = useClockSettings();
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const runs = s.snap?.runs ?? [];

  useEffect(() => training.connect(), []);

  // Re-render once when the toast expires so it animates out.
  const [, force] = useState(0);
  useEffect(() => {
    if (!s.toast) return;
    const t = window.setTimeout(() => force((x) => x + 1), TOAST_MS);
    return () => window.clearTimeout(t);
  }, [s.toast]);

  // Replay: step the cursor through runs in time order, animating each one.
  useEffect(() => {
    if (!playing) return;
    const step = () => {
      const next = training.cursor == null ? 0 : training.cursor + 1;
      if (next >= runs.length) {
        training.setCursor(null);
        setPlaying(false);
        return;
      }
      training.setCursor(next);
      training.animateRun(runs[next]);
    };
    if (training.cursor == null || training.cursor >= runs.length - 1) {
      training.setCursor(-1);
    }
    step();
    const t = window.setInterval(step, STEP_MS / speed);
    return () => window.clearInterval(t);
  }, [playing, runs, speed]);

  const nodes: TrainingNodeType[] = useMemo(
    () =>
      T_NODES.map((def) => ({
        id: def.id,
        type: "tnode",
        position: { x: def.x, y: def.y },
        data: { def, onOpenPipeline },
      })),
    [onOpenPipeline],
  );

  const weights = s.weights();
  const visible = s.visibleRuns();
  const edges: AnimEdgeType[] = T_EDGES.map((e) => {
    const w = weights.get(e.id);
    const script = T_NODES.find((n) => n.id === e.to)?.script;
    const run = script ? s.latestBy(script) : undefined;
    const label = run ? (
      <>
        <span className="el-row">
          <b>{fmtSeconds(run.total_seconds)}</b>
          {run.usd > 0 && <> · {fmtUsd(run.usd)}</>}
        </span>
        <span className="el-row el-sub">
          {s.countBy(script!)} runs · w {(w?.weight ?? 0).toFixed(2)}
        </span>
      </>
    ) : (
      <span className="el-row el-sub">w {(w?.weight ?? 0).toFixed(2)}</span>
    );
    return {
      id: e.id,
      source: e.from,
      target: e.to,
      type: "anim",
      data: {
        variant: e.variant,
        weight: w?.weight ?? 0,
        showLabel: (w?.weight ?? 0) > 0 || hover === e.id,
        label,
        highlighted: hover === e.id,
        particles: training.particles,
      },
    };
  });

  const toastVisible = s.toast && Date.now() - s.toast.at < TOAST_MS;
  const current = s.cursor == null ? visible[visible.length - 1] : visible[s.cursor];
  const totalSeconds = visible.reduce((a, r) => a + (r.total_seconds ?? 0), 0);
  const totalUsd = visible.reduce((a, r) => a + r.usd, 0);

  return (
    <div className="training-layout">
      <div className="kpibar">
        <div className="kpi">
          <div className="kpi-label">Runs</div>
          <div className="kpi-value">{visible.length}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Compute time</div>
          <div className="kpi-value">{fmtSeconds(totalSeconds)}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">API spend</div>
          <div className="kpi-value">{fmtUsd(totalUsd)}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Heads in manifest</div>
          <div className="kpi-value">{s.snap?.manifest_heads ?? "–"}</div>
        </div>
        <div className="kpi kpi-wide">
          <div className="kpi-label">Source</div>
          <div className="kpi-value small">
            <span className={`badge ${s.connected ? "badge-live" : "badge-off"}`}>{s.connected ? "LIVE" : "OFFLINE"}</span> runs/*/report.json,
            refreshed on change
          </div>
        </div>
      </div>
      <div className="pipeline-main">
        <div className="canvas">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onEdgeMouseEnter={(_, e) => setHover(e.id)}
            onEdgeMouseLeave={() => setHover(null)}
            nodesDraggable={false}
            minZoom={0.2}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={28} size={1} color="var(--grid)" />
            <Controls showInteractive={false} />
            <AutoFit />
          </ReactFlow>
          <AnimatePresence>
            {toastVisible && (
              <motion.div className="toast" initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                {s.toast!.text}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        <aside className="side">
          <div className="card">
            <div className="card-title">{s.cursor == null ? "Latest run" : "Run at cursor"}</div>
            <RunCard run={current} />
          </div>
          <div className="card">
            <AucChart runs={visible} />
          </div>
        </aside>
      </div>
      <Timeline
        runs={runs}
        cursor={s.cursor}
        playing={playing}
        onPlay={() => {
          if (clock.paused) clock.setPaused(false);
          setPlaying((p) => !p);
        }}
        onPick={(i) => {
          setPlaying(false);
          training.setCursor(i);
          if (i != null) training.animateRun(runs[i]);
        }}
      />
    </div>
  );
}
