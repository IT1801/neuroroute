"""Re-save a trained LightGBM router (train_lgbm.py joblib) in the neutral format src/ loads.

Neutral = no pickle, no training/ classes: LightGBM model strings (each seed member cut at its
best iteration), isotonic thresholds as JSON, the kNN index as npz, the cleaning settings and
the two-step knobs as JSON, plus the CLS-output ONNX encoder and its tokenizer.json copied
next to them. Layout: src/neuroroute/artifacts/manifest.py.

Run (from the repo root; reads the trained artifact, writes only --out):
    python -m training.export.export_router --run sprout-lgbm-v6-knn-20261203T211201Z \
        --data-root /path/to/main/repo --out artifacts/router
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from neuroroute.artifacts.manifest import (
    ROUTER_FORMAT,
    CleaningMeta,
    EncoderMeta,
    HeadMeta,
    IsotonicMeta,
    KnnMeta,
    Knob,
    Pattern,
    RouterMeta,
)
from training.features.features import FEATURE_NAMES
from training.models.train_lgbm import ARTIFACT, ROUTER
from training.settings import load_config

ONNX_REL = Path("training/cache/onnx/bge-small-en-v1.5/model_fp32.onnx")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_file(repo: str, name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, local_files_only=True))


def _isotonic(cal: Any) -> IsotonicMeta:
    (cc,) = cal.calibrated_classifiers_
    (iso,) = cc.calibrators
    if iso.out_of_bounds != "clip":
        raise ValueError("only out_of_bounds='clip' isotonic is supported")
    return IsotonicMeta(
        x=[float(v) for v in iso.X_thresholds_],
        y=[float(v) for v in iso.y_thresholds_],
        increasing=bool(iso.increasing_),
    )


def _members(cal: Any) -> list[Any]:
    (cc,) = cal.calibrated_classifiers_
    est = cc.estimator
    return list(getattr(est, "estimator", est).members)


def export(run_id: str, data_root: Path, out: Path, onnx: Path) -> Path:
    cfg = load_config()
    art = joblib.load(data_root / "artifacts/heads" / run_id / ARTIFACT)
    report = json.loads((data_root / "runs" / run_id / "report.json").read_text())
    dest = out / run_id
    (dest / "heads").mkdir(parents=True, exist_ok=True)
    (dest / "encoder").mkdir(parents=True, exist_ok=True)

    heads: dict[str, HeadMeta] = {}
    n_features = 0
    for name, cal in art["heads"].items():
        files = []
        for i, m in enumerate(_members(cal)):
            rel = f"heads/{name}_{i}.txt"
            (dest / rel).write_text(m.booster_.model_to_string(num_iteration=m.best_iteration_))
            files.append(rel)
            n_features = int(m.n_features_in_)
        heads[name] = HeadMeta(members=files, calibration=_isotonic(cal))

    knn = None
    if art.get("knn"):
        k = art["knn"]
        np.savez(
            dest / "knn.npz",
            emb=np.asarray(k["emb"], np.float32),
            values=np.asarray(k["values"], np.float32),
        )
        knn = KnnMeta(file="knn.npz", ks=list(k["ks"]), chunk_rows=int(k["chunk_rows"]))

    enc_name = art["encoder"]
    shutil.copyfile(onnx, dest / "encoder/model.onnx")
    shutil.copyfile(_hf_file(enc_name, "tokenizer.json"), dest / "encoder/tokenizer.json")
    st_cfg = json.loads(_hf_file(enc_name, "sentence_bert_config.json").read_text())
    pool = json.loads(_hf_file(enc_name, "1_Pooling/config.json").read_text())
    if not pool.get("pooling_mode_cls_token"):
        raise ValueError(f"{enc_name}: expected CLS pooling")

    c = cfg.cleaning
    targets = report["two_step"][ROUTER]["targets"]
    meta = RouterMeta(
        format=ROUTER_FORMAT,
        source_run_id=run_id,
        encoder=EncoderMeta(
            name=enc_name,
            onnx="encoder/model.onnx",
            tokenizer="encoder/tokenizer.json",
            max_seq_length=int(art["routing_max_seq_length"]),
            do_lower_case=bool(st_cfg.get("do_lower_case", False)),
            pooling="cls",
            dim=int(pool["word_embedding_dimension"]),
            sha256={
                "model.onnx": _sha(dest / "encoder/model.onnx"),
                "tokenizer.json": _sha(dest / "encoder/tokenizer.json"),
            },
        ),
        cleaning=CleaningMeta(
            strip_prefixes=list(c.strip_prefixes),
            replace_patterns=[Pattern(pattern=r.pattern, repl=r.repl) for r in c.replace_patterns],
            question_first_marker=c.question_first_marker,
            question_first_min_chars=c.question_first_min_chars,
            max_chars=c.max_chars,
        ),
        hand_features=list(art["hand_features"]),
        knn=knn,
        heads=heads,
        two_step_targets={
            t: None if v is None else Knob(a=v["knob"]["a"], b=v["knob"]["b"])
            for t, v in targets.items()
        },
        n_features=n_features,
    )
    if meta.hand_features != FEATURE_NAMES:
        raise ValueError("hand features differ from training/features/features.py")
    (dest / "router.json").write_text(meta.model_dump_json(indent=1))
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=None)
    a = ap.parse_args()
    dest = export(a.run, a.data_root, a.out, a.onnx or a.data_root / ONNX_REL)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
