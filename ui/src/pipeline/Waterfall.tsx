// Gantt view of one request's spans. Bars grow in start order, like a replay.
import { motion } from "framer-motion";
import { fmtMs, fmtUsd } from "../shared/stats";
import type { Span } from "../shared/types";
import { TIER_COLOR, usePipeline } from "./liveStore";
import { nodeForSpan, NODES } from "./topology";

const REPLAY_S = 1.6;

function spanLabel(s: Span): string {
  const node = nodeForSpan(s);
  const base =
    node === "tools"
      ? `tool · ${(s.meta?.tool as string) ?? s.name}`
      : node === "verifier" && s.meta?.verifier_model
        ? `verifier · ${s.meta.verifier_model.split("/").pop()}`
        : (NODES.find((n) => n.id === node)?.label ?? node);
  return s.attempt > 0 ? `${base} · attempt ${s.attempt}` : base;
}

export function Waterfall() {
  const s = usePipeline();
  const r = (s.selectedReq && s.reqs.get(s.selectedReq)) || s.latestFinished();
  if (!r || !r.spans.length) {
    return (
      <div className="waterfall card">
        <p className="empty">The trace of the latest request will play here.</p>
      </div>
    );
  }
  const spans = [...r.spans].sort((a, b) => a.started_at - b.started_at);
  const t0 = r.start?.started_at ?? spans[0].started_at;
  const total = Math.max(r.trace?.total_ms ?? 0, ...spans.map((x) => x.started_at - t0 + x.duration_ms), 1);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="waterfall card">
      <div className="wf-head">
        <span className="wf-title">{r.start?.text ?? r.id}</span>
        <span className="wf-meta">
          {r.trace ? (
            <>
              {r.trace.tier_path.join(" → ")} · <b>{fmtMs(r.trace.total_ms)}</b> · <b>{fmtUsd(r.trace.total_usd)}</b> ·{" "}
              {r.trace.final_status}
            </>
          ) : (
            "running…"
          )}
        </span>
      </div>
      <div className="wf-body" key={r.id}>
        <div className="wf-axis">
          {ticks.map((t) => (
            <span key={t} style={{ left: `${t * 100}%` }}>
              {fmtMs(total * t)}
            </span>
          ))}
        </div>
        {spans.map((sp) => {
          const start = (sp.started_at - t0) / total;
          const width = Math.max(0.004, sp.duration_ms / total);
          const color = sp.meta?.discarded ? "var(--ink-3)" : sp.tier ? TIER_COLOR[sp.tier] : "var(--ink-2)";
          return (
            <div className="wf-row" key={sp.span_id}>
              <span className="wf-name" title={sp.name}>
                {spanLabel(sp)}
                {sp.meta?.discarded && <em> discarded</em>}
                {sp.meta?.speculative && !sp.meta?.discarded && <em> speculative</em>}
              </span>
              <div className="wf-track">
                <motion.div
                  className={`wf-bar${sp.meta?.discarded ? " is-discarded" : ""}`}
                  style={{ left: `${start * 100}%`, background: color, transformOrigin: "left center" }}
                  initial={{ width: 0, opacity: 0.3 }}
                  animate={{ width: `${width * 100}%`, opacity: 1 }}
                  transition={{ delay: start * REPLAY_S, duration: Math.max(0.15, width * REPLAY_S), ease: "easeOut" }}
                />
              </div>
              <span className="wf-num">{fmtMs(sp.duration_ms)}</span>
              <span className="wf-num">{sp.usd ? fmtUsd(sp.usd) : ""}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
