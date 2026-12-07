"""Embed every prompt once with the frozen encoder, and flag near duplicates.

Writes training/cache/embeddings/<key>.npy plus <key>.near_dup.npy, where the
key hashes encoder name + max length + dataset contents. Changing the encoder or
the dataset invalidates the cache automatically (docs/13 §6, §11).

Run:  python -m training.features.embed
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.settings import TrainConfig, load_config


def cache_key(cfg: TrainConfig, df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(f"{cfg.encoder.name}|{cfg.encoder.max_seq_length}".encode())
    h.update("".join(df["id"] + df["text_hash"]).encode())
    return h.hexdigest()[:16]


def embedding_paths(cfg: TrainConfig, df: pd.DataFrame) -> tuple[Path, Path, Path]:
    d = cfg.path(cfg.encoder.embeddings_dir)
    k = cache_key(cfg, df)
    return d / f"{k}.npy", d / f"{k}.near_dup.npy", d / f"{k}.json"


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(cfg: TrainConfig, texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    device = resolve_device(cfg.encoder.device)
    model = SentenceTransformer(cfg.encoder.name, device=device)
    model.max_seq_length = cfg.encoder.max_seq_length
    print(f"encoding {len(texts)} texts with {cfg.encoder.name} on {device}")
    emb = model.encode(
        texts,
        batch_size=cfg.encoder.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return np.asarray(emb, dtype=np.float32)


def routing_embeddings(cfg: TrainConfig, df: pd.DataFrame) -> np.ndarray:
    """Embeddings at the routing length (D-017), rows aligned with `df`; cached like the rest."""
    length = cfg.encoder.routing_max_seq_length
    cfg_r = cfg.model_copy(
        update={"encoder": cfg.encoder.model_copy(update={"max_seq_length": length})}
    )
    path, _, _ = embedding_paths(cfg_r, df)
    if path.exists():
        return np.load(path)
    emb = encode(cfg_r, df["router_text"].tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def near_duplicates(cfg: TrainConfig, emb: np.ndarray, split: pd.Series) -> np.ndarray:
    """True for rows to drop as near duplicates (embeddings are L2-normalized, so @ is cosine).

    - calibration/eval rows too similar to any train row (leakage)
    - train rows too similar to an *earlier* train row (redundant weight)
    """
    thr, step = cfg.dedupe.near_dup_cosine, cfg.dedupe.chunk_rows
    train_idx = np.flatnonzero((split == "train").to_numpy())
    train = emb[train_idx]
    flag = np.zeros(len(emb), dtype=bool)

    held = np.flatnonzero((split != "train").to_numpy())
    for i in range(0, len(held), step):
        idx = held[i : i + step]
        flag[idx] = (emb[idx] @ train.T).max(axis=1) >= thr

    for i in range(0, len(train_idx), step):
        sims = train[i : i + step] @ train.T
        # Only compare against earlier rows: keep the first of each duplicate group.
        later = np.arange(len(train_idx))[None, :] >= np.arange(i, i + len(sims))[:, None]
        sims[later] = -1.0
        flag[train_idx[i : i + step]] = sims.max(axis=1) >= thr
    return flag


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(
        cfg.path(cfg.data.labels_path), columns=["id", "text_hash", "router_text", "split"]
    )
    emb_path, dup_path, meta_path = embedding_paths(cfg, df)
    if emb_path.exists() and dup_path.exists():
        print(f"cache hit: {emb_path.name} — nothing to do")
        return

    emb_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    emb = encode(cfg, df["router_text"].tolist())
    secs = time.perf_counter() - t0
    np.save(emb_path, emb)

    dup = near_duplicates(cfg, emb, df["split"])
    np.save(dup_path, dup)
    by_split = pd.Series(dup).groupby(df["split"].to_numpy()).sum().to_dict()

    meta = {
        "encoder": cfg.encoder.name,
        "max_seq_length": cfg.encoder.max_seq_length,
        "rows": len(df),
        "dim": int(emb.shape[1]),
        "encode_seconds": round(secs, 1),
        "rows_per_second": round(len(df) / secs, 1),
        "near_dup_cosine": cfg.dedupe.near_dup_cosine,
        "near_dup_by_split": {k: int(v) for k, v in by_split.items()},
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
