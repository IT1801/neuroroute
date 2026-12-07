"""SPROUT parquet -> one labelled table (training/cache/sprout_labels.parquet).

Label = the cheapest tier whose model's judge score >= `sufficient_score`.
If no tier suffices, the row gets `unsolved_label` (the top tier, D-004).

Run:  python -m training.data.prepare_sprout
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from training.data.clean import TextCleaner, label_noise_mask
from training.settings import ModelsConfig, TrainConfig, load_config, load_models

_SCORE_RE = re.compile(r'"correctness_score"\s*:\s*([0-9.]+)')
_WS_RE = re.compile(r"\s+")
_BATCH_ROWS = 2000


def parse_score(cell: dict[str, object] | None) -> float | None:
    """Extract the judge's correctness_score; None if absent or unparseable."""
    if not cell:
        return None
    raw = cell.get("judge_response")
    if not isinstance(raw, str):
        return None
    try:
        return float(json.loads(raw)["correctness_score"])
    except (ValueError, KeyError, TypeError):
        m = _SCORE_RE.search(raw)
        return float(m.group(1)) if m else None


def norm_hash(text: str) -> str:
    return hashlib.sha256(_WS_RE.sub(" ", text.strip().lower()).encode()).hexdigest()


def _token(cell: dict[str, object] | None, field: str) -> int:
    v = cell.get(field) if cell else None
    return int(v) if isinstance(v, int) else 0


def read_split(files: list[Path], models: ModelsConfig, cfg: TrainConfig) -> pd.DataFrame:
    tiers, peers = cfg.labels.tiers, cfg.labels.peers
    cols = {t: models.tier_role(t).sprout_column for t in tiers}
    peer_cols = {f"peer_score_{t}_{i}": c for t, cs in peers.items() for i, c in enumerate(cs)}
    diff_cols = cfg.labels.difficulty_models
    wanted = list(
        dict.fromkeys(["key", "dataset", "prompt", *cols.values(), *peer_cols.values(), *diff_cols])
    )
    thr = cfg.labels.sufficient_score
    parts: list[pd.DataFrame] = []
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=_BATCH_ROWS, columns=wanted):
            b = batch.to_pydict()
            out: dict[str, list[object]] = {
                "id": b["key"],
                "source_full": b["dataset"],
                "prompt": b["prompt"],
            }
            for t, c in cols.items():
                cells = b[c]
                out[f"score_{t}"] = [parse_score(x) for x in cells]
                out[f"in_tok_{t}"] = [_token(x, "num_input_tokens") for x in cells]
                out[f"out_tok_{t}"] = [_token(x, "num_output_tokens") for x in cells]
            for name, c in peer_cols.items():
                out[name] = [parse_score(x) for x in b[c]]
            passes = [[(parse_score(x) or 0.0) >= thr for x in b[c]] for c in diff_cols]
            out["difficulty_frac"] = list(map(float, (sum(map(np.array, passes)) / len(diff_cols))))
            parts.append(pd.DataFrame(out))
    return pd.concat(parts, ignore_index=True)


def assign_labels(df: pd.DataFrame, cfg: TrainConfig) -> pd.Series:
    lab = cfg.labels
    label = pd.Series(lab.unsolved_label, index=df.index, dtype=object)
    # Walk from most to least expensive so the cheapest sufficient tier wins.
    for t in reversed(lab.tiers):
        ok = df[f"score_{t}"].fillna(0.0) >= lab.sufficient_score
        label[ok] = t
    return label


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    cache = cfg.path(cfg.data.cache_dir)
    tiers = cfg.labels.tiers

    frames = []
    for hf_split, our_split in cfg.data.split_map.items():
        files = sorted(cache.glob(f"{hf_split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no {hf_split}-*.parquet in {cache}")
        df = read_split(files, models, cfg)
        df["split"] = our_split
        frames.append(df)
        print(f"read {hf_split:<10} -> {our_split:<11} {len(df):>6} rows from {len(files)} file(s)")
    df = pd.concat(frames, ignore_index=True)

    missing = df[[f"score_{t}" for t in tiers]].isna().sum()
    print("unparseable/missing scores per tier (treated as insufficient):", missing.to_dict())

    df["source"] = df["source_full"].str.split("/").str[:2].str.join("/")
    clean = TextCleaner.from_cfg(cfg.cleaning)
    df["router_text"] = df["prompt"].map(clean)
    df["text_hash"] = df["router_text"].map(norm_hash)
    df["label"] = assign_labels(df, cfg)
    sufficient = df[[f"score_{t}" for t in tiers]].fillna(0.0) >= cfg.labels.sufficient_score
    df["unsolved"] = ~sufficient.any(axis=1)
    df["label_noisy"] = label_noise_mask(df, cfg.cleaning, tiers)

    changed = (df["router_text"] != df["prompt"].str.split().str.join(" ")).groupby(df["source"])
    print("rows whose text was cleaned, by source:", changed.mean().round(3).to_dict())

    # Exact dedupe: within a split keep the first; across splits train wins,
    # then calibration, so eval never shares a prompt with anything trained on.
    order = {s: i for i, s in enumerate(["train", "calibration", "eval"])}
    df["_o"] = df["split"].map(order)
    before = df.groupby("split").size()
    df = df.sort_values(["_o"], kind="stable").drop_duplicates("text_hash", keep="first")
    df = df.drop(columns="_o").reset_index(drop=True)
    after = df.groupby("split").size()
    print("exact-dedupe removed:", (before - after).to_dict())

    out = cfg.path(cfg.data.labels_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"\nwrote {out.relative_to(cfg.path(Path()))}  ({len(df)} rows)")
    print("\nlabel distribution by split:")
    print(pd.crosstab(df["split"], df["label"], normalize="index").round(3).to_string())
    print("\nlabel-noisy rows (excluded from train/calibration only):")
    print(df.groupby("split")["label_noisy"].agg(["sum", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
