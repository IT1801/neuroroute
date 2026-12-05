import { useCallback, useEffect, useState } from "react";
import { ReactFlowProvider } from "@xyflow/react";
import { pipeline, usePipeline } from "./pipeline/liveStore";
import { PipelineView } from "./pipeline/PipelineView";
import { TrainingView } from "./training/TrainingView";

type Tab = "pipeline" | "training";
type Theme = "system" | "light" | "dark";

function readStored<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(key) as T) ?? fallback;
  } catch {
    return fallback;
  }
}

function writeStored(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage blocked: the setting just won't persist
  }
}

function SourceBadge() {
  const s = usePipeline();
  const h = s.hello;
  if (!s.connected || !h) return <span className="badge badge-off" title={s.error ?? "connecting"}>CONNECTING</span>;
  return h.source === "live" ? (
    <span className="badge badge-live" title={h.reason}>
      ● LIVE
    </span>
  ) : (
    <span className="badge badge-sim" title={h.reason}>
      SIMULATED DATA
    </span>
  );
}

// Simulated / Live / Auto switch (user decision 2026-12-06, D-027). Auto = config
// `live.source`: live if spans were written in the last `fresh_seconds`, else simulated.
function SourceSwitch() {
  const s = usePipeline();
  const opts = [
    ["auto", "Auto"],
    ["live", "Live"],
    ["simulated", "Simulated"],
  ] as const;
  return (
    <div className="seg" role="radiogroup" aria-label="Pipeline data source">
      {opts.map(([v, label]) => (
        <button key={v} role="radio" aria-checked={s.source === v} className={s.source === v ? "on" : ""} onClick={() => pipeline.connect(v)}>
          {label}
        </button>
      ))}
    </div>
  );
}

export function App() {
  const [tab, setTab] = useState<Tab>(() => readStored<Tab>("nr.tab", "pipeline"));
  const [theme, setTheme] = useState<Theme>(() => readStored<Theme>("nr.theme", "dark"));

  useEffect(() => {
    writeStored("nr.tab", tab);
  }, [tab]);

  useEffect(() => {
    writeStored("nr.theme", theme);
    if (theme === "system") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const openPipeline = useCallback(() => setTab("pipeline"), []);
  const s = usePipeline();

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden />
          NeuroRoute
          <span className="brand-sub">compute-path DAG</span>
        </div>
        <nav className="tabs main-tabs" role="tablist">
          <button role="tab" aria-selected={tab === "pipeline"} className={tab === "pipeline" ? "on" : ""} onClick={() => setTab("pipeline")}>
            Request pipeline
          </button>
          <button role="tab" aria-selected={tab === "training"} className={tab === "training" ? "on" : ""} onClick={() => setTab("training")}>
            Training
          </button>
        </nav>
        <div className="topbar-right">
          {tab === "pipeline" && <SourceSwitch />}
          {tab === "pipeline" && <SourceBadge />}
          <select className="theme-select" value={theme} onChange={(e) => setTheme(e.target.value as Theme)} aria-label="Theme">
            <option value="dark">Dark</option>
            <option value="light">Light</option>
            <option value="system">System</option>
          </select>
        </div>
      </header>
      {tab === "pipeline" && s.hello?.source === "simulated" && (
        <div className="sim-banner">
          Simulated spans: {s.hello.reason}. Latency and cost come from config/base/dag_ui.yaml and models.yaml, so they are
          not results. Run a query above, or pick Live, to see the real pipeline.
        </div>
      )}
      <main className="view">
        <ReactFlowProvider key={tab}>
          {tab === "pipeline" ? <PipelineView /> : <TrainingView onOpenPipeline={openPipeline} />}
        </ReactFlowProvider>
      </main>
    </div>
  );
}
