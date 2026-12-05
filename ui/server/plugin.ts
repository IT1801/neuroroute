// Vite plugin: serves the live data streams from inside the dev server, so the whole
// UI runs with one `npm run dev`.
//
//   GET  /api/stream/pipeline   SSE: hello, request, span, trace
//   GET  /api/stream/training   SSE: snapshot (re-sent whenever runs/ changes)
//   POST /api/sim/inject?scenario=<id>
//   POST /api/sim/rate?value=<req/s>
import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
import { loadConfig, type DagUiConfig } from "./config";
import { Simulator, type PipelineEvent } from "./simulator";
import { SpanTail } from "./spanTail";
import { scanTraining, trainingFingerprint } from "./training";
import type { PipelineHello } from "../src/shared/types";

type Client = ServerResponse;

function sse(res: ServerResponse, event: string, data: unknown): void {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function openSse(req: IncomingMessage, res: ServerResponse, onClose: () => void): void {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });
  const ping = setInterval(() => res.write(": ping\n\n"), 15000);
  req.on("close", () => {
    clearInterval(ping);
    onClose();
  });
}

function chooseSource(cfg: DagUiConfig, override: string | null): { source: "live" | "simulated"; reason: string } {
  const want = override ?? cfg.live.source;
  const file = path.join(cfg.repoRoot, cfg.live.spans_path);
  if (want === "simulated") return { source: "simulated", reason: "source=simulated" };
  if (want === "live") return { source: "live", reason: `tailing ${cfg.live.spans_path}` };
  if (fs.existsSync(file)) {
    const ageS = (Date.now() - fs.statSync(file).mtimeMs) / 1000;
    if (ageS <= cfg.live.fresh_seconds) return { source: "live", reason: `tailing ${cfg.live.spans_path}` };
    return { source: "simulated", reason: `${cfg.live.spans_path} idle for ${Math.round(ageS)}s` };
  }
  return { source: "simulated", reason: `no pipeline output at ${cfg.live.spans_path} yet` };
}

export function neurorouteData(opts: { repoRoot: string }): Plugin {
  const pipelineClients = new Map<Client, "live" | "simulated">();
  const trainingClients = new Set<Client>();
  let cfg: DagUiConfig | null = null;
  let sim: Simulator | null = null;
  let tail: SpanTail | null = null;
  let trainingTimer: NodeJS.Timeout | null = null;
  let trainingFp = "";

  const config = () => (cfg ??= loadConfig(opts.repoRoot));

  const broadcast = (source: "live" | "simulated") => (e: PipelineEvent) => {
    for (const [res, s] of pipelineClients) if (s === source) sse(res, e.type, e.data);
  };

  const ensureProducers = () => {
    const sources = new Set(pipelineClients.values());
    if (sources.has("simulated")) {
      sim ??= new Simulator(config(), broadcast("simulated"));
      sim.start();
    } else sim?.stop();
    if (sources.has("live")) {
      const c = config();
      tail ??= new SpanTail(path.join(c.repoRoot, c.live.spans_path), c.live.poll_ms, broadcast("live"));
      tail.start();
    } else tail?.stop();
  };

  const hello = (source: "live" | "simulated", reason: string): PipelineHello => {
    const c = config();
    return {
      source,
      reason,
      weights: { w_traffic: c.weights.w_traffic, w_cost: c.weights.w_cost, w_risk: c.weights.w_risk },
      criticality: c.weights.criticality,
      label_top_k: c.weights.label_top_k,
      estimator_label: c.simulator.estimator.label,
      estimator_measured: c.estimatorMeasuredFrom,
      models: c.models,
      tools: Object.keys(c.simulator.tools),
      scenarios: Object.entries(c.simulator.scenarios).map(([id, s]) => ({ id, label: s.label })),
      query: { default_mode: c.query.default_mode, history_max: c.query.history_max },
      arrivals_per_second: sim?.rate ?? c.simulator.arrivals_per_second,
      max_arrivals_per_second: c.simulator.max_arrivals_per_second,
    };
  };

  const pushTraining = (force: boolean) => {
    const c = config();
    const fp = trainingFingerprint(c);
    if (!force && fp === trainingFp) return;
    trainingFp = fp;
    const snap = scanTraining(c);
    for (const res of trainingClients) sse(res, "snapshot", snap);
  };

  return {
    name: "neuroroute-data",
    configureServer(server) {
      // Config edits apply without restarting the dev server.
      server.watcher.add(path.join(opts.repoRoot, "config/base"));
      server.watcher.on("change", (f) => {
        if (!f.includes(`${path.sep}config${path.sep}base${path.sep}`)) return;
        const rate = sim?.rate;
        cfg = null;
        sim?.stop();
        sim = null;
        tail?.stop();
        tail = null;
        ensureProducers();
        if (sim && rate !== undefined) (sim as Simulator).setRate(rate);
      });

      server.middlewares.use((req, res, next) => {
        const url = new URL(req.url ?? "/", "http://localhost");

        if (url.pathname === "/api/stream/pipeline") {
          let choice: { source: "live" | "simulated"; reason: string };
          try {
            choice = chooseSource(config(), url.searchParams.get("source"));
          } catch (err) {
            res.statusCode = 500;
            res.end(`config error: ${(err as Error).message}`);
            return;
          }
          openSse(req, res, () => {
            pipelineClients.delete(res);
            ensureProducers();
          });
          sse(res, "hello", hello(choice.source, choice.reason));
          pipelineClients.set(res, choice.source);
          ensureProducers();
          return;
        }

        if (url.pathname === "/api/stream/training") {
          openSse(req, res, () => {
            trainingClients.delete(res);
            if (!trainingClients.size && trainingTimer) {
              clearInterval(trainingTimer);
              trainingTimer = null;
            }
          });
          trainingClients.add(res);
          sse(res, "snapshot", scanTraining(config()));
          trainingTimer ??= setInterval(() => pushTraining(false), config().training.poll_ms);
          return;
        }

        if (req.method === "POST" && url.pathname === "/api/sim/inject") {
          const id = url.searchParams.get("scenario") ?? "";
          if (!sim || !config().simulator.scenarios[id]) {
            res.statusCode = sim ? 404 : 409;
            res.end(sim ? `unknown scenario ${id}` : "simulator not running");
            return;
          }
          sim.runRequest(id);
          res.end("ok");
          return;
        }

        if (req.method === "POST" && url.pathname === "/api/sim/rate") {
          const v = Number(url.searchParams.get("value"));
          if (!sim || !Number.isFinite(v)) {
            res.statusCode = 400;
            res.end("bad rate");
            return;
          }
          sim.setRate(v);
          res.end(String(sim.rate));
          return;
        }

        next();
      });
    },
  };
}
