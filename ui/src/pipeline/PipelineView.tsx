import { useEffect, useMemo, useState } from "react";
import { Background, Controls, ReactFlow, type Node } from "@xyflow/react";
import { AnimatedEdge, type AnimEdgeType } from "../shared/AnimatedEdge";
import { AutoFit } from "../shared/AutoFit";
import { fmtInt, fmtMs, fmtUsd } from "../shared/stats";
import type { RouterVersion } from "../shared/types";
import { pipeline, usePipeline } from "./liveStore";
import { PipelineNode, type PipelineNodeType } from "./PipelineNode";
import { EDGES, NODES, nodeForSpan } from "./topology";
import { KpiBar } from "./KpiBar";
import { QueryBar } from "./QueryBar";
import { SidePanel } from "./SidePanel";
import { Waterfall } from "./Waterfall";

const nodeTypes = { pnode: PipelineNode };
const edgeTypes = { anim: AnimatedEdge };

const initialNodes: PipelineNodeType[] = NODES.map((def) => ({
  id: def.id,
  type: "pnode",
  position: { x: def.x, y: def.y },
  data: { def },
  draggable: true,
}));

export function PipelineView() {
  const s = usePipeline();
  const [nodes, setNodes] = useState<PipelineNodeType[]>(initialNodes);
  const [hover, setHover] = useState<string | null>(null);

  useEffect(() => {
    pipeline.connect();
  }, []);

  const { map: weights, list } = s.weights();
  const topK = useMemo(
    () => new Set(list.filter((w) => w.weight > 0).slice(0, s.hello?.label_top_k ?? 8).map((w) => w.id)),
    [list, s.hello?.label_top_k],
  );
  const sel = s.selected;
  const selectedNode = sel?.type === "node" ? sel.id : null;

  // Story-first (D-027): in Live, light up the path the focused request took (the one picked
  // in the side panel, else the latest finished) and dim everything else.
  const focus = s.hello?.source === "live" ? (s.selectedReq && s.reqs.get(s.selectedReq)) || s.latestFinished() : undefined;
  const path = useMemo(() => {
    if (!focus) return null;
    const set = new Set<string>(["input"]);
    for (const sp of focus.spans) set.add(nodeForSpan(sp));
    if (focus.trace) set.add(focus.trace.final_status === "ok" ? "response" : "abstain");
    return set;
  }, [focus, focus?.spans.length, focus?.trace]);
  // D-046: label Estimator / Verifier with the version the focused request ran; with no
  // request in focus, follow the query bar's V1 / V2 choice. Simulated requests model V1.
  const version: RouterVersion =
    (focus && s.versionOf(focus)) ?? (s.hello?.source === "simulated" ? "v1" : s.queryVersion);
  const shownNodes = useMemo(
    () => nodes.map((n) => ({ ...n, data: { ...n.data, version, onPath: path ? path.has(n.id) : undefined } })),
    [nodes, path, version],
  );

  const edges: AnimEdgeType[] = EDGES.map((e) => {
    const agg = s.edges.get(e.id);
    const w = weights.get(e.id);
    const isSel = sel?.type === "edge" && sel.id === e.id;
    const touchesNode = selectedNode != null && (e.from === selectedNode || e.to === selectedNode);
    const p50 = agg?.lat.pct(50);
    const avgUsd = agg && agg.count ? agg.usd / agg.count : 0;
    const label =
      e.variant === "exit" ? (
        <span className="el-row">
          <b>{fmtInt(agg?.count ?? 0)}</b> req
        </span>
      ) : e.variant === "back" ? (
        <span className="el-row el-back">
          ↺ escalate <b>×{fmtInt(agg?.count ?? 0)}</b>
        </span>
      ) : (
        <>
          <span className="el-row">
            <b>{fmtMs(p50)}</b>
            {avgUsd > 0 && <> · {fmtUsd(avgUsd)}</>}
          </span>
          <span className="el-row el-sub">
            n {fmtInt(agg?.count ?? 0)} · w {(w?.weight ?? 0).toFixed(2)}
          </span>
        </>
      );
    return {
      id: e.id,
      source: e.from,
      target: e.to,
      type: "anim",
      zIndex: Math.round((w?.weight ?? 0) * 10),
      data: {
        variant: e.variant,
        lane: e.lane,
        weight: w?.weight ?? 0,
        showLabel: (agg?.count ?? 0) > 0 && (topK.has(e.id) || isSel || touchesNode || hover === e.id || e.variant === "back"),
        label,
        highlighted: isSel || touchesNode || hover === e.id,
        dimmed: (selectedNode != null && !touchesNode) || (path != null && !(path.has(e.from) && path.has(e.to))),
        particles: pipeline.particles,
      },
    };
  });

  return (
    <div className="pipeline-layout has-qdock">
      <KpiBar />
      <div className="pipeline-main">
        <div className="canvas">
          <ReactFlow
            nodes={shownNodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodesChange={(changes) =>
              setNodes((ns) => {
                // Only positions, selection and measured sizes change; apply them in place.
                // `measured` must be kept: shownNodes copies every node when a request is
                // focused, and React Flow 12 hides a node whose copy has no measured size
                // (it does not re-measure, the DOM did not change). Dropping it blanked the
                // whole graph under React 19.
                const next = [...ns];
                for (const c of changes) {
                  const i = next.findIndex((n) => "id" in c && n.id === c.id);
                  if (i < 0) continue;
                  if (c.type === "position" && c.position) next[i] = { ...next[i], position: c.position };
                  if (c.type === "select") next[i] = { ...next[i], selected: c.selected };
                  if (c.type === "dimensions" && c.dimensions) next[i] = { ...next[i], measured: c.dimensions };
                }
                return next;
              })
            }
            onNodeClick={(_, n: Node) => pipeline.select({ type: "node", id: n.id })}
            onEdgeClick={(_, e) => pipeline.select({ type: "edge", id: e.id })}
            onEdgeMouseEnter={(_, e) => setHover(e.id)}
            onEdgeMouseLeave={() => setHover(null)}
            onPaneClick={() => pipeline.select(null)}
            minZoom={0.2}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={28} size={1} color="var(--grid)" />
            <Controls showInteractive={false} />
            <AutoFit />
          </ReactFlow>
          <Legend />
        </div>
        <SidePanel />
      </div>
      <Waterfall />
      {/* Pinned to the bottom of the window (D-027); outside the grid flow. */}
      <QueryBar />
    </div>
  );
}

function Legend() {
  return (
    <div className="legend">
      {(["T0", "T1", "T2", "T3"] as const).map((t) => (
        <span key={t}>
          <i style={{ background: `var(--tier-${t})` }} />
          {t}
        </span>
      ))}
      <span>
        <i className="lg-dot" /> tool call
      </span>
      <span>
        <i style={{ background: "var(--status-warning)" }} /> escalate
      </span>
      <span>
        <i style={{ background: "var(--status-critical)" }} /> abstain
      </span>
      <span className="lg-note">line width = edge weight</span>
    </div>
  );
}
