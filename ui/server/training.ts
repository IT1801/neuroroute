// Scans runs/*/report.json into TrainingRun records for the training DAG.
// Reports differ per script, so every read is defensive: a missing field drops the
// metric, never the run.
import fs from "node:fs";
import path from "node:path";
import type { DagUiConfig } from "./config";
import type { Metric, TrainingFiles, TrainingRun, TrainingScript, TrainingSnapshot } from "../src/shared/types";

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function classify(runId: string, r: any): TrainingScript | null {
  if (r.jev_call_stats) return "jev_eval";
  if (r.fidelity_vs_torch) return "onnx_router";
  if (/live-check/.test(runId)) return "live_check";
  if (/lgbm-tune.*seeds/.test(runId)) return "tune_seeds";
  if (/lgbm-tune/.test(runId)) return "tune_lgbm";
  if (/^sprout-lgbm-/.test(runId)) return "train_lgbm";
  if (/^sprout-(tier|improve)-/.test(runId)) return "train_tier";
  return null;
}

function runTimestamp(runId: string, fallback: number): number {
  const m = runId.match(/(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/);
  if (!m) return fallback;
  return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]);
}

function push(out: Metric[], label: string, value: unknown, fmt: Metric["fmt"]): void {
  if (num(value)) out.push({ label, value, fmt });
}

function metricsFor(script: TrainingScript, r: any, cfg: DagUiConfig): { metrics: Metric[]; usd: number } {
  const m: Metric[] = [];
  let usd = 0;
  switch (script) {
    case "train_lgbm": {
      const s = r.heads?.small_suffices?.estimators?.lgbm?.calibrated;
      const md = r.heads?.medium_suffices?.estimators?.lgbm?.calibrated;
      push(m, "AUC small", s?.auc, "auc");
      push(m, "AUC medium", md?.auc, "auc");
      push(m, "ECE small", s?.ece, "auc");
      push(m, "router p95", r.latency?.router_total?.p95_ms, "ms");
      break;
    }
    case "train_tier": {
      const h = r.heads?.small_suffices?.estimators?.probe_logreg?.calibrated;
      const t = r.heads?.tier?.estimators?.probe_logreg?.calibrated ?? r.estimators?.probe_logreg?.calibrated;
      push(m, "AUC small", h?.auc, "auc");
      push(m, "tier acc", t?.accuracy, "pct");
      push(m, "ECE tier", t?.ece, "auc");
      break;
    }
    case "tune_lgbm": {
      push(m, "AUC small", r.heads?.small_suffices?.final?.tuned?.auc_eval, "auc");
      push(m, "AUC medium", r.heads?.medium_suffices?.final?.tuned?.auc_eval, "auc");
      break;
    }
    case "tune_seeds": {
      push(m, "seeds small", r.heads?.small_suffices?.chosen, "int");
      push(m, "seeds medium", r.heads?.medium_suffices?.chosen, "int");
      const k = r.heads?.small_suffices?.chosen;
      push(m, "AUC small", r.heads?.small_suffices?.final?.[String(k)]?.auc_eval, "auc");
      break;
    }
    case "onnx_router": {
      const best = r.results?.["onnx/int8/L128"];
      push(m, "int8 size", r.onnx_size_mb?.int8, "mb");
      push(m, "int8 cos", r.fidelity_vs_torch?.int8?.mean_cos, "auc");
      push(m, "AUC small", best?.heads?.small_suffices?.auc, "auc");
      push(m, "router p95", best?.latency?.router_total?.p95_ms, "ms");
      break;
    }
    case "jev_eval": {
      const stats = Object.values<any>(r.jev_call_stats ?? {});
      const calls = stats.reduce((s, x) => s + (x.calls ?? 0), 0);
      const tokens = stats.reduce((s, x) => s + (x.input_tokens ?? 0), 0);
      usd = (tokens * cfg.training.jev_price_in_per_mtok) / 1e6;
      push(m, "calls", calls, "int");
      push(m, "Jev p50 max", Math.max(...stats.map((x) => x.latency_p50_ms ?? 0)), "ms");
      push(m, "Jev p95 max", Math.max(...stats.map((x) => x.latency_p95_ms ?? 0)), "ms");
      push(m, "ours AUC", r.systems?.ours?.heads?.small_suffices?.auc, "auc");
      break;
    }
    case "live_check": {
      push(m, "billed", r.total_usd, "usd");
      usd = num(r.total_usd) ? r.total_usd : 0;
      break;
    }
  }
  return { metrics: m, usd };
}

export function scanTraining(cfg: DagUiConfig): TrainingSnapshot {
  const runsDir = path.join(cfg.repoRoot, cfg.training.runs_dir);
  const runs: TrainingRun[] = [];
  if (fs.existsSync(runsDir)) {
    for (const runId of fs.readdirSync(runsDir)) {
      const file = path.join(runsDir, runId, "report.json");
      if (!fs.existsSync(file)) continue;
      let r: any;
      try {
        r = JSON.parse(fs.readFileSync(file, "utf8"));
      } catch {
        continue; // mid-write; picked up next poll
      }
      const script = classify(runId, r);
      if (!script) continue;
      const { metrics, usd } = metricsFor(script, r, cfg);
      runs.push({
        run_id: runId,
        script,
        ts: runTimestamp(runId, fs.statSync(file).mtimeMs),
        total_seconds: num(r.total_seconds) ? r.total_seconds : null,
        usd,
        rows: r.rows_used ?? r.rows ?? null,
        metrics,
        stub: r.stub === true,
      });
    }
  }
  runs.sort((a, b) => a.ts - b.ts);

  let manifestHeads = 0;
  try {
    const mf = JSON.parse(fs.readFileSync(path.join(cfg.repoRoot, cfg.training.manifest_path), "utf8"));
    manifestHeads = Array.isArray(mf.heads) ? mf.heads.length : 0;
  } catch {
    manifestHeads = 0;
  }
  return {
    runs,
    manifest_heads: manifestHeads,
    files: trainingFiles(cfg.repoRoot),
    weights: {
      w_traffic: cfg.weights.w_traffic,
      w_cost: cfg.weights.w_cost,
      w_risk: cfg.weights.w_risk,
      criticality: cfg.training.criticality ?? {},
    },
    generated_at: Date.now(),
  };
}

function countFiles(dir: string, re: RegExp): number {
  try {
    return fs.readdirSync(dir).filter((f) => re.test(f)).length;
  } catch {
    return 0;
  }
}

function countLines(file: string): number {
  try {
    const buf = fs.readFileSync(file);
    let n = 0;
    for (const b of buf) if (b === 10) n++;
    return n;
  } catch {
    return 0;
  }
}

/** Facts about the training cache, for the data nodes that have no run report. */
function trainingFiles(root: string): TrainingFiles {
  const cache = path.join(root, "training/cache");
  let labelsMb: number | null = null;
  try {
    labelsMb = +(fs.statSync(path.join(cache, "sprout_labels.parquet")).size / 1e6).toFixed(1);
  } catch {
    labelsMb = null;
  }
  const jevDir = path.join(cache, "jev");
  let jevRows = 0;
  try {
    for (const f of fs.readdirSync(jevDir)) if (f.endsWith(".jsonl")) jevRows += countLines(path.join(jevDir, f));
  } catch {
    jevRows = 0;
  }
  return {
    sprout_parquets: countFiles(path.join(cache, "sprout"), /\.parquet$/),
    labels_mb: labelsMb,
    embedding_files: countFiles(path.join(cache, "embeddings"), /\.npy$/),
    jev_cache_rows: jevRows,
  };
}

/** Cheap change detector: run dirs and their report mtimes. */
export function trainingFingerprint(cfg: DagUiConfig): string {
  const runsDir = path.join(cfg.repoRoot, cfg.training.runs_dir);
  if (!fs.existsSync(runsDir)) return "";
  return fs
    .readdirSync(runsDir)
    .map((d) => {
      const f = path.join(runsDir, d, "report.json");
      return fs.existsSync(f) ? `${d}:${fs.statSync(f).mtimeMs}` : "";
    })
    .join("|");
}
