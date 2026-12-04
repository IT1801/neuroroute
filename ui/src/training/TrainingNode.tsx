import { memo } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { AnimatedNumber } from "../shared/AnimatedNumber";
import { useClock } from "../shared/clock";
import { fmtInt, fmtMs, fmtPct, fmtSeconds, fmtUsd } from "../shared/stats";
import type { Metric } from "../shared/types";
import { training } from "./trainingStore";
import type { TNodeDef } from "./topology";

export type TrainingNodeType = Node<{ def: TNodeDef; onOpenPipeline: () => void }, "tnode">;

const FLASH_WINDOW = 1100;

export const fmtMetric = (m: Metric) => (v: number) => {
  switch (m.fmt) {
    case "auc":
      return v.toFixed(3);
    case "pct":
      return fmtPct(v, 1);
    case "ms":
      return fmtMs(v);
    case "mb":
      return `${v.toFixed(1)} MB`;
    case "usd":
      return fmtUsd(v);
    case "s":
      return fmtSeconds(v);
    default:
      return fmtInt(Math.round(v));
  }
};

function relTime(ts: number): string {
  const d = (Date.now() - ts) / 1000;
  if (d < 3600) return `${Math.max(1, Math.round(d / 60))}m ago`;
  if (d < 86400) return `${Math.round(d / 3600)}h ago`;
  return `${Math.round(d / 86400)}d ago`;
}

function DataFacts({ id }: { id: string }) {
  const f = training.snap?.files;
  if (!f) return null;
  const rows = training.latestBy("train_lgbm")?.rows ?? training.visibleRuns().find((r) => r.rows)?.rows;
  switch (id) {
    case "sprout":
      return <div className="tn-facts">{f.sprout_parquets} parquet shards cached</div>;
    case "prepare":
      return <div className="tn-facts">labels {f.labels_mb != null ? `${f.labels_mb} MB` : "not built"}</div>;
    case "clean":
      return rows ? <div className="tn-facts">train rows {fmtInt(rows.train ?? 0)}</div> : null;
    case "embed":
      return <div className="tn-facts">{f.embedding_files} embedding arrays</div>;
    case "artifacts":
      return <div className="tn-facts">{training.snap?.manifest_heads ?? 0} heads in manifest</div>;
    case "jev":
      return <div className="tn-facts">{fmtInt(f.jev_cache_rows)} cached answers</div>;
    default:
      return null;
  }
}

function TrainingNodeImpl({ data, selected }: NodeProps<TrainingNodeType>) {
  const { def } = data;
  const vt = useClock();
  const flash = training.flashes.latest(def.id, vt, FLASH_WINDOW);
  const k = flash ? 1 - (vt - flash.at) / FLASH_WINDOW : 0;
  const run = def.script ? training.latestBy(def.script) : undefined;
  const count = def.script ? training.countBy(def.script) : 0;
  const idle = def.script != null && count === 0;

  return (
    <div
      className={`tnode kind-${def.kind}${selected ? " is-selected" : ""}${idle ? " is-idle" : ""}`}
      style={
        flash
          ? { boxShadow: `0 0 0 ${1 + 2 * k}px ${flash.color}, 0 0 ${30 * k}px ${flash.color}`, transform: `scale(${1 + 0.05 * k})` }
          : undefined
      }
    >
      {flash && <span key={flash.key} className="ripple" style={{ borderColor: flash.color }} />}
      <Handle type="target" position={Position.Left} className="handle" />
      <div className="pnode-head">
        <span className="pnode-stage">{def.kind}</span>
        <span className="pnode-title mono">{def.label}</span>
      </div>
      <div className="pnode-sub">{def.blurb}</div>
      {def.script && (
        <>
          {idle ? (
            <div className="tn-facts">no runs yet</div>
          ) : (
            <>
              <div className="tn-run">
                <b>{count}</b> run{count === 1 ? "" : "s"} · last {run ? relTime(run.ts) : "–"}
                {run?.stub && <span className="stub">stub</span>}
              </div>
              <div className="tn-metrics">
                {run?.metrics.slice(0, 4).map((m) => (
                  <span key={m.label} className="metric">
                    <span>{m.label}</span>
                    <AnimatedNumber value={m.value} format={fmtMetric(m)} />
                  </span>
                ))}
              </div>
            </>
          )}
        </>
      )}
      {!def.script && <DataFacts id={def.id} />}
      {def.kind === "runtime" && (
        <button className="btn btn-ghost tn-link nodrag" onClick={data.onOpenPipeline}>
          open request pipeline →
        </button>
      )}
      <Handle type="source" position={Position.Right} className="handle" />
    </div>
  );
}

export const TrainingNode = memo(TrainingNodeImpl);
