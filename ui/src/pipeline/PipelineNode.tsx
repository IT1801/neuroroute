import { memo } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { useClock } from "../shared/clock";
import { fmtMs, fmtUsd } from "../shared/stats";
import { pipeline } from "./liveStore";
import type { RouterVersion } from "../shared/types";
import type { PNodeDef } from "./topology";

/** onPath: true = on the focused request's path, false = dimmed, undefined = no focus (D-027).
 *  version: the version the shown request ran (else the query bar's choice), D-046. */
export type PipelineNodeType = Node<{ def: PNodeDef; onPath?: boolean; version?: RouterVersion }, "pnode">;

const FLASH_WINDOW = 900;

function ToolChips() {
  const vt = useClock();
  const tools = pipeline.hello?.tools ?? [];
  return (
    <div className="tool-chips">
      {tools.map((t) => {
        const f = pipeline.flashes.latest(`tools:${t}`, vt, FLASH_WINDOW);
        const a = pipeline.tools.get(t);
        const k = f ? 1 - (vt - f.at) / FLASH_WINDOW : 0;
        return (
          <span
            key={t}
            className="tool-chip"
            style={f ? { borderColor: f.color, boxShadow: `0 0 ${10 * k}px ${f.color}` } : undefined}
            title={a ? `${t}: ${a.count} calls · p50 ${fmtMs(a.lat.pct(50))}` : t}
          >
            {t}
            <b>{a?.count ?? 0}</b>
          </span>
        );
      })}
    </div>
  );
}

function PipelineNodeImpl({ data, selected }: NodeProps<PipelineNodeType>) {
  const { def } = data;
  const vt = useClock();
  const flash = pipeline.flashes.latest(def.id, vt, FLASH_WINDOW);
  const k = flash ? 1 - (vt - flash.at) / FLASH_WINDOW : 0;
  const agg = pipeline.nodes.get(def.id);
  const model = def.role ? pipeline.hello?.models[def.role] : undefined;
  const sub =
    data.version === "v2" && def.v2
      ? def.v2
      : def.id === "estimator"
        ? pipeline.hello?.estimator_label
        : model
          ? model.model.split("/").pop()
          : def.blurb;
  const tierCls = def.tier ? ` tier-${def.tier}` : "";

  return (
    <div
      className={`pnode group-${def.group}${tierCls}${selected ? " is-selected" : ""}${flash ? " is-flash" : ""}${data.onPath === false ? " is-off-path" : ""}${data.onPath ? " is-on-path" : ""}`}
      style={
        flash
          ? {
              boxShadow: `0 0 0 ${1 + 2 * k}px ${flash.color}, 0 0 ${28 * k}px ${flash.color}`,
              transform: `scale(${1 + 0.045 * k})`,
            }
          : undefined
      }
    >
      {flash && <span key={flash.key} className="ripple" style={{ borderColor: flash.color }} />}
      <Handle type="target" position={Position.Left} className="handle" />
      <div className="pnode-head">
        <span className="pnode-stage">{def.stage}</span>
        <span className="pnode-title">{def.label}</span>
      </div>
      <div className="pnode-sub" title={sub}>
        {sub}
      </div>
      {def.id === "tools" ? (
        <ToolChips />
      ) : (
        <div className="pnode-stats">
          <span title="spans through this node">
            n <b>{agg?.count ?? 0}</b>
          </span>
          {def.group !== "entry" && def.group !== "exit" && (
            <>
              <span title="p50 latency">
                <b>{fmtMs(agg?.lat.pct(50))}</b>
              </span>
              {(agg?.usd ?? 0) > 0 && (
                <span title="average cost per span">
                  <b>{fmtUsd((agg?.usd ?? 0) / (agg?.count || 1))}</b>
                </span>
              )}
            </>
          )}
          {def.group === "exit" && agg && (
            <span title="end-to-end p50 for requests ending here">
              e2e <b>{fmtMs(agg.lat.pct(50))}</b>
            </span>
          )}
        </div>
      )}
      <Handle type="source" position={Position.Right} className="handle" />
    </div>
  );
}

export const PipelineNode = memo(PipelineNodeImpl);
