"""Human-readable rendering of a Response + Trace for the CLI."""

from __future__ import annotations

from neuroroute.core.contracts.enums import LatencySource, RunMode, Status
from neuroroute.core.contracts.trace import Response, Span, Trace


def _ms(spans: list[Span]) -> tuple[float, bool]:
    est = any(s.meta.get("latency_source") == LatencySource.ESTIMATED.value for s in spans)
    return sum(s.duration_ms for s in spans), est


def _lat(ms: float, estimated: bool) -> str:
    return f"{ms:,.0f} ms" + (" (ESTIMATED)" if estimated else "")


def render(resp: Response, trace: Trace, spans_path: str) -> str:
    out: list[str] = []
    flag = ""
    if resp.status is Status.LOW_CONFIDENCE:
        flag = "  [LOW CONFIDENCE - abstained: every tier failed verification]"
    elif resp.status is Status.UNVERIFIED:
        flag = "  [UNVERIFIED - the top tier's answer failed verification]"
    elif resp.status is not Status.OK:
        flag = f"  [{resp.status.value}]"
    tier = resp.final_tier.name if resp.final_tier is not None else "-"
    out.append(f"=== Answer ({tier}, {resp.final_model}){flag}")
    if resp.alert:
        out.append(resp.alert)
    out.append(resp.text.rstrip() or "(empty)")
    out.append("")
    out.append(f"=== Trace {trace.request_id}  ({trace.trace_id})")
    if resp.mode is RunMode.REPLAY:
        out.append(
            "mode: REPLAY - answers are SPROUT's stored responses; model latency is ESTIMATED; "
            "the verifier is a STAND-IN (SPROUT judge score)"
        )
    else:
        out.append("mode: LIVE (OpenRouter)")
    if trace.gate is not None and trace.gate.hit is not None:
        out.append(
            f"T0 {trace.gate.hit} hit" + (f" ({trace.gate.intent})" if trace.gate.intent else "")
        )
    v = trace.verdict
    if v is not None:
        risk = f"{v.risk.value.value} (conf {v.risk.confidence:.2f})" if v.risk else "UNKNOWN"
        out.append(f"risk: {risk}")
        if v.tier_odds is not None:
            out.append(
                f"estimator: {v.tier_odds.estimator}  P(T1 good)={v.tier_odds.p_t1_good:.4f}  "
                f"P(T2 good)={v.tier_odds.p_t2_good:.4f}"
            )
        if v.needs_tools:
            tools = ", ".join(f"{k.value}={p:.2f}" for k, p in v.needs_tools.items())
            out.append(f"tool need: {tools}")
        if v.degraded:
            out.append("DEGRADED: " + "; ".join(v.degraded_reasons))
    if trace.tier_choice is not None:
        out.append(f"route: rule {trace.tier_choice.rule}: {trace.tier_choice.rationale}")
    out.append("tier_path: " + " -> ".join(t.name for t in resp.tier_path))
    by_id = {s.span_id: s for s in trace.spans}
    for i, a in enumerate(trace.attempts):
        spans = [by_id[sid] for sid in a.span_ids if sid in by_id]
        ms, est = _ms(spans)
        d = a.draft
        out.append(
            f"  attempt {i}: {a.tier.name} {d.model}  tokens {d.tokens_in}/{d.tokens_out}  "
            f"${d.usd:.6f}  {_lat(ms, est)}"
        )
        if d.tool_results:
            out.append(
                "    tools: "
                + ", ".join(f"{r.tool.value}={'ok' if r.ok else 'FAILED'}" for r in d.tool_results)
            )
        if d.error:
            out.append(f"    generation error: {d.error}")
        vv = a.confidence.verdict
        if vv is not None:
            tag = " [STAND-IN]" if vv.stand_in else ""
            out.append(f"    verifier{tag} {vv.verifier_model}: {vv.label.value} - {vv.reason}")
        out.append(f"    decision: {a.decision.action} - {a.decision.reason}")
    out.append(
        f"total: ${resp.total_usd:.6f}  {_lat(resp.total_ms, resp.latency_estimated)}  "
        f"tokens {resp.total_tokens}  status {resp.status.value}"
    )
    out.append(f"spans + trace appended to {spans_path}")
    return "\n".join(out) + "\n"
