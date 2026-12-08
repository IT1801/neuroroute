import { useEffect, useState } from "react";
import { fmtMs, fmtUsd } from "../shared/stats";
import { VERSION_NAME, type RouterVersion } from "../shared/types";
import { pipeline, usePipeline } from "./liveStore";

// POST /v1/ask on the NeuroRoute API (src/neuroroute/api/app.py), proxied by the dev
// server (config/base/dag_ui.yaml `query.api_url`). User decision 2026-12-06 (D-027).

type Mode = "replay" | "live";
// D-036: v1 = trained router + LLM check; v2 = Jev routes and checks (live only).
type Version = RouterVersion;

interface AskResult {
  response: {
    request_id: string;
    text: string;
    status: string;
    tier_path: string[];
    final_model: string;
    total_ms: number;
    total_usd: number;
    escalations: number;
    degraded: boolean;
    mode: Mode;
    version?: Version;
    latency_estimated: boolean;
    verifier_reasons: string[];
    // D-034: set when the answer's final verifier check did not pass.
    alert?: string | null;
  };
  tier_choice: { tier: string; rule: number; rationale: string; prefetch: string[] } | null;
  risk: string | null;
  steps: { label: string; text: string; detail: string | null; tone: "ok" | "info" | "warn" | "bad" }[];
}

interface Entry {
  id: number;
  query: string;
  mode: Mode;
  version: Version;
  result?: AskResult;
  error?: string;
}

let nextId = 1;

export function QueryBar() {
  const s = usePipeline();
  const cfg = s.hello?.query;
  const [text, setText] = useState("");
  const [mode, setMode] = useState<Mode | null>(null);
  const [version, setVersion] = useState<Version>("v1");
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState<Entry[]>([]);
  const [shown, setShown] = useState<number | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const activeMode: Mode = mode ?? cfg?.default_mode ?? "replay";
  // Live needs a passcode on the deployed app (D-028); kept for this browser tab only.
  const [passcode, setPasscode] = useState(() => sessionStorage.getItem("nr.livePass") ?? "");
  const needPass = activeMode === "live" && !!s.hello?.live_requires_passcode;
  // V2 calls Jev for real, so it is live-only (user decision 2026-12-07).
  const activeVersion: Version = activeMode === "live" ? version : "v1";
  const entry = history.find((e) => e.id === shown);
  // The graph labels its Estimator / Verifier by this choice when no request is focused (D-046).
  useEffect(() => pipeline.setQueryVersion(activeVersion), [activeVersion]);

  // Showing an entry also focuses its request in the graph (path highlight, D-027).
  function show(e: Entry) {
    setShown(e.id);
    if (e.result) pipeline.selectReq(e.result.response.request_id);
  }

  async function run() {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true);
    pipeline.connect("live"); // watch this query's spans arrive
    const e: Entry = { id: nextId++, query: q, mode: activeMode, version: activeVersion };
    try {
      const headers: Record<string, string> = { "content-type": "application/json" };
      if (activeMode === "live" && passcode) headers["x-live-passcode"] = passcode;
      const r = await fetch("/v1/ask", {
        method: "POST",
        headers,
        body: JSON.stringify({ text: q, mode: activeMode, version: activeVersion }),
      });
      if (r.status === 403) sessionStorage.removeItem("nr.livePass");
      else if (r.ok && activeMode === "live" && passcode) sessionStorage.setItem("nr.livePass", passcode);
      if (r.ok) e.result = (await r.json()) as AskResult;
      else {
        const body = await r.json().catch(() => null);
        e.error =
          body?.detail ?? (r.status >= 500 ? "NeuroRoute API is not running. Start it with `make serve`." : `HTTP ${r.status}`);
      }
    } catch {
      e.error = "NeuroRoute API is not reachable. Start it with `make serve`.";
    }
    setHistory((h) => [e, ...h].slice(0, cfg?.history_max ?? 20));
    show(e);
    setBusy(false);
  }

  return (
    <div className="qdock">
      <div className="qdock-inner">
        {showHistory && history.length > 0 && (
          <ul className="qb-history">
            {history.map((h) => (
              <li key={h.id}>
                <button className={h.id === shown ? "on" : ""} onClick={() => show(h)}>
                  <span className={`qb-dot ${h.error ? "err" : h.result?.response.status ?? ""}`} />
                  <span className="qb-h-q">{h.query}</span>
                  <span className="qb-h-meta">
                    {h.mode} · {h.version.toUpperCase()} · {h.error ? "error" : `${h.result!.response.tier_path.join("→")} · ${fmtUsd(h.result!.response.total_usd)}`}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}

        {entry && <ResultCard entry={entry} onClose={() => setShown(null)} />}

        {activeMode === "replay" && !entry && (s.hello?.examples.length ?? 0) > 0 && (
          <div className="qb-examples">
            <span className="qb-ex-label">Try (free):</span>
            {s.hello!.examples.map((ex) => (
              <button key={ex} className="qb-chip" title={ex} onClick={() => setText(ex)}>
                {ex.length > 60 ? `${ex.slice(0, 57)}…` : ex}
              </button>
            ))}
          </div>
        )}

        <div className="qb-bar">
          <span className="qb-label">
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden>
              <circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" strokeWidth="2" />
              <path d="M20 20l-4-4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
            Ask NeuroRoute
          </span>
          <input
            className="qb-input"
            value={text}
            placeholder={activeMode === "replay" ? "Ask a question (replay: SPROUT prompts, greetings, cached)" : "Ask anything (live: paid model calls)"}
            onChange={(ev) => setText(ev.target.value)}
            onKeyDown={(ev) => ev.key === "Enter" && run()}
            disabled={busy}
            aria-label="Query"
          />
          <div className="seg" role="radiogroup" aria-label="Query mode">
            {(["replay", "live"] as const).map((m) => (
              <button key={m} role="radio" aria-checked={activeMode === m} className={activeMode === m ? "on" : ""} onClick={() => setMode(m)}>
                {m === "replay" ? "Replay (free)" : "Live ($)"}
              </button>
            ))}
          </div>
          <div className="seg" role="radiogroup" aria-label="Router version">
            {(["v1", "v2"] as const).map((v) => (
              <button
                key={v}
                role="radio"
                aria-checked={activeVersion === v}
                className={activeVersion === v ? "on" : ""}
                onClick={() => setVersion(v)}
                disabled={v === "v2" && activeMode !== "live"}
                title={
                  v === "v2" && activeMode !== "live"
                    ? "V2 · Jev runs in live mode only"
                    : v === "v1"
                      ? "Our trained router picks the tier; an LLM from another family checks the answer"
                      : "Jev picks the tier and checks the answer"
                }
              >
                {VERSION_NAME[v]}
              </button>
            ))}
          </div>
          {needPass && (
            <input
              className="qb-pass"
              type="password"
              value={passcode}
              placeholder="Live passcode"
              onChange={(ev) => setPasscode(ev.target.value)}
              onKeyDown={(ev) => ev.key === "Enter" && run()}
              aria-label="Live passcode"
            />
          )}
          <button className="qb-run" onClick={run} disabled={busy || !text.trim() || (needPass && !passcode)}>
            {busy ? "Running…" : "Run"}
          </button>
          <button className="qb-hist-btn" onClick={() => setShowHistory((v) => !v)} disabled={!history.length} aria-expanded={showHistory}>
            History ({history.length})
          </button>
        </div>
      </div>
    </div>
  );
}

function ResultCard({ entry, onClose }: { entry: Entry; onClose: () => void }) {
  const head = (
    <div className="qb-res-head">
      <b className="qb-q">{entry.query}</b>
      <button className="qb-close" onClick={onClose} aria-label="Close">
        ×
      </button>
    </div>
  );
  if (entry.error)
    return (
      <div className="qb-result qb-error">
        {head}
        <div>{entry.error}</div>
      </div>
    );
  const r = entry.result!.response;
  return (
    <div className="qb-result">
      {head}
      <div className="qb-story">
        <div className="qb-answer-box">
          <div className="qb-sec">
            Answer
            <span className={`qb-status ${r.status}`}>{r.status.replace("_", " ")}</span>
            <span className="qb-mode">
              {r.mode === "replay" ? "REPLAY · stored answers, estimated latency" : "LIVE"} ·{" "}
              {(r.version ?? entry.version) === "v2"
                ? "V2 · Jev routes and checks"
                : r.mode === "replay"
                  ? "V1 · Trained router"
                  : "V1 · Trained router + LLM check"}
            </span>
          </div>
          {r.alert && (
            <div className="qb-alert" role="alert">
              {r.alert}
            </div>
          )}
          <div className="qb-answer">{r.text || <i>(empty answer)</i>}</div>
          <div className="qb-summary">
            <span>
              {r.tier_path.map((t, i) => (
                <span key={i}>
                  {i > 0 && " → "}
                  <i className="qb-tier" style={{ background: `var(--tier-${t})` }} />
                  {t}
                </span>
              ))}
            </span>
            <span>{fmtUsd(r.total_usd)}</span>
            <span>
              {fmtMs(r.total_ms)}
              {r.latency_estimated && " (est.)"}
            </span>
          </div>
        </div>
        <div className="qb-steps-box">
          <div className="qb-sec">What happened</div>
          <ol className="qb-steps">
            {entry.result!.steps.map((st, i) => (
              <li key={i} className={`tone-${st.tone}`} title={st.detail ?? undefined}>
                <span className="qb-step-label">{st.label}</span>
                <span className="qb-step-text">
                  {st.text}
                  {st.detail && <span className="qb-step-detail">{st.detail}</span>}
                </span>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </div>
  );
}
