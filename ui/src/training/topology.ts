// The offline training pipeline (training/*.py) as a graph. Each script's run walks
// a fixed path from the data source to its outputs; that path is what animates.
import type { TrainingScript } from "../shared/types";
import type { EdgeVariant } from "../shared/AnimatedEdge";

export type TNodeKind = "data" | "step" | "script" | "artifact" | "external" | "runtime";

export interface TNodeDef {
  id: string;
  label: string;
  file?: string;
  kind: TNodeKind;
  script?: TrainingScript;
  x: number;
  y: number;
  blurb: string;
}

export interface TEdgeDef {
  id: string;
  from: string;
  to: string;
  variant: EdgeVariant;
}

export const T_NODES: TNodeDef[] = [
  { id: "sprout", label: "SPROUT dataset", kind: "data", x: 0, y: 60, blurb: "HF CARROT-LLM-Routing/SPROUT-o3mini" },
  { id: "prepare", label: "prepare_sprout", file: "training/data/prepare_sprout.py", kind: "step", x: 270, y: 60, blurb: "cheapest sufficient tier → labels" },
  { id: "clean", label: "clean", file: "training/data/clean.py", kind: "step", x: 540, y: 60, blurb: "router_text, label filters" },
  { id: "embed", label: "embed", file: "training/features/embed.py", kind: "step", x: 810, y: -90, blurb: "bge-small, near-dup flags" },
  { id: "features", label: "features", file: "training/features/features.py", kind: "step", x: 810, y: 230, blurb: "cheap hand features" },
  // D-022: nearest-neighbour outcome features; the index ships with the router artifact.
  { id: "knn", label: "knn", file: "training/features/knn.py", kind: "step", x: 1080, y: 270, blurb: "neighbour outcome features (D-022)" },
  { id: "tune_lgbm", label: "tune_lgbm", file: "training/experiments/tune_lgbm.py", kind: "script", script: "tune_lgbm", x: 1080, y: -150, blurb: "regularisation per head" },
  { id: "tune_seeds", label: "tune_seeds", file: "training/experiments/tune_seeds.py", kind: "script", script: "tune_seeds", x: 1080, y: 60, blurb: "seed ensemble size K" },
  { id: "train_tier", label: "train_tier", file: "training/models/train_tier.py", kind: "script", script: "train_tier", x: 1350, y: -400, blurb: "linear probes, label study" },
  { id: "train_lgbm", label: "train_lgbm", file: "training/models/train_lgbm.py", kind: "script", script: "train_lgbm", x: 1350, y: 60, blurb: "LightGBM router heads" },
  { id: "artifacts", label: "artifacts", file: "artifacts/manifest.json", kind: "artifact", x: 1620, y: -150, blurb: "joblib heads + manifest" },
  { id: "onnx_router", label: "onnx_router", file: "training/export/onnx_router.py", kind: "script", script: "onnx_router", x: 1620, y: 250, blurb: "ONNX + int8 encoder" },
  // D-030 / D-033: these runs used local stand-ins (laya, startlux). The Jev API was never
  // accessed, so nothing here may be labelled as Jev results.
  { id: "jev", label: "Jev stand-ins (local)", kind: "external", x: 1620, y: -430, blurb: "laya · startlux, not Jev" },
  { id: "jev_eval", label: "jev_eval", file: "training/experiments/jev_eval.py", kind: "script", script: "jev_eval", x: 1890, y: -330, blurb: "stand-ins vs V1 router (not Jev)" },
  { id: "live_check", label: "live_check", file: "training/experiments/live_check.py", kind: "script", script: "live_check", x: 1890, y: -90, blurb: "real models + judge" },
  // V1 = the trained router since the D-035 renumbering (V2 is Jev). Wording: D-046.
  { id: "estimator_v1", label: "Estimator V1 · Trained router", kind: "runtime", x: 1890, y: 250, blurb: "stage 3 of the request pipeline" },
];

const e = (from: string, to: string, variant: EdgeVariant = "main"): TEdgeDef => ({ id: `${from}->${to}`, from, to, variant });

export const T_EDGES: TEdgeDef[] = [
  e("sprout", "prepare"),
  e("prepare", "clean"),
  e("clean", "embed"),
  e("clean", "features"),
  e("embed", "tune_lgbm"),
  e("embed", "tune_seeds"),
  e("embed", "train_tier"),
  e("embed", "train_lgbm"),
  e("features", "train_lgbm"),
  e("embed", "knn"),
  e("knn", "train_lgbm"),
  e("tune_lgbm", "train_lgbm", "spec"),
  e("tune_seeds", "train_lgbm", "spec"),
  e("train_tier", "artifacts"),
  e("train_lgbm", "artifacts"),
  e("train_lgbm", "onnx_router"),
  e("onnx_router", "estimator_v1"),
  e("artifacts", "jev_eval"),
  e("jev", "jev_eval"),
  e("artifacts", "live_check"),
];

const DATA = ["sprout->prepare", "prepare->clean", "clean->embed"];

/** Edges a run of each script traverses, in order. */
export const RUN_PATH: Record<TrainingScript, string[]> = {
  train_tier: [...DATA, "embed->train_tier", "train_tier->artifacts"],
  tune_lgbm: [...DATA, "embed->tune_lgbm", "tune_lgbm->train_lgbm"],
  tune_seeds: [...DATA, "embed->tune_seeds", "tune_seeds->train_lgbm"],
  train_lgbm: [
    ...DATA,
    "clean->features",
    "embed->knn",
    "embed->train_lgbm",
    "features->train_lgbm",
    "knn->train_lgbm",
    "train_lgbm->artifacts",
  ],
  onnx_router: [...DATA, "embed->train_lgbm", "train_lgbm->onnx_router", "onnx_router->estimator_v1"],
  jev_eval: ["artifacts->jev_eval", "jev->jev_eval"],
  live_check: ["artifacts->live_check"],
};

/** Edges whose target is the script node itself: these carry the run's time and cost. */
export function inputEdgesOf(script: TrainingScript): string[] {
  return T_EDGES.filter((x) => x.to === script).map((x) => x.id);
}
