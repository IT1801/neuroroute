"""The benchmark sample: SPROUT eval rows, stratified by source, with stored answers.

Read-only over the SPROUT cache (location from `data.root`). Deterministic for a given
config: the same seed and data always give the same 300 ids, recorded in the run dir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bench.core.contracts import BenchItem, StoredAnswer
from bench.core.settings import BenchConfig, ModelsConfig


def load_eval_rows(cfg: BenchConfig) -> pd.DataFrame:
    """The configured split of the prepared SPROUT labels, near duplicates removed."""
    path = cfg.data_path(cfg.data.labels_path)
    if not path.exists():
        raise FileNotFoundError(f"SPROUT labels not found at {path}; pass --data-root")
    full = pd.read_parquet(path)
    keep = (full["split"] == cfg.data.split).to_numpy().copy()
    if cfg.data.exclude_near_dups:
        keep &= ~_near_dup_mask(cfg, len(full))
    return full[keep].reset_index(drop=True)


def _near_dup_mask(cfg: BenchConfig, n_rows: int) -> np.ndarray:
    d = cfg.data_path(cfg.data.near_dup_dir)
    matches = [m for f in sorted(d.glob("*.near_dup.npy")) if len(m := np.load(f)) == n_rows]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one near-duplicate mask with {n_rows} rows in {d}, "
            f"found {len(matches)}; run `python -m training.features.embed` or set "
            "data.exclude_near_dups: false"
        )
    return matches[0].astype(bool)


def allocate(sizes: pd.Series, n: int, min_per_source: int) -> dict[str, int]:
    """Proportional allocation with a per-source floor; largest remainder for rounding."""
    sizes = sizes.sort_index()
    floor = sizes.clip(upper=min_per_source)
    if floor.sum() > n:
        raise ValueError(f"min_per_source x sources ({floor.sum()}) exceeds n ({n})")
    rest = n - int(floor.sum())
    spare = sizes - floor
    if spare.sum() < rest:
        raise ValueError(f"only {int(sizes.sum())} rows available, need {n}")
    exact = spare / spare.sum() * rest
    alloc = np.floor(exact).astype(int)
    short = rest - int(alloc.sum())
    order = (exact - alloc).sort_values(ascending=False, kind="stable").index[:short]
    alloc[order] += 1
    alloc = (alloc + floor).clip(upper=sizes)
    return {str(k): int(v) for k, v in alloc.items()}


def sample_rows(cfg: BenchConfig, rows: pd.DataFrame) -> pd.DataFrame:
    sc = cfg.sample
    if sc.method == "uniform":
        return rows.sample(n=sc.n, random_state=sc.seed).reset_index(drop=True)
    alloc = allocate(rows["source"].value_counts(), sc.n, sc.min_per_source)
    parts = [
        rows[rows["source"] == src].sample(n=k, random_state=sc.seed) for src, k in alloc.items()
    ]
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def _raw_answers(cfg: BenchConfig, models: ModelsConfig, ids: list[str]) -> pd.DataFrame:
    """Golden answers and stored response texts for `ids`, from the raw SPROUT parquets."""
    files = _parquet_files(cfg)
    roles = {t: models.tier_role(t) for t in cfg.tiers}
    if "verifier" in models.roles:
        roles["verifier"] = models.roles["verifier"]
    cols = ["key", "golden_answer", *sorted({r.sprout_column for r in roles.values()})]
    table = pq.read_table(files, columns=cols, filters=[("key", "in", ids)]).to_pandas()
    out = pd.DataFrame({"id": table["key"], "golden_answer": table["golden_answer"]})
    for name, r in roles.items():
        col = table[r.sprout_column]
        out[f"text_{name}"] = [c.get("response") if isinstance(c, dict) else None for c in col]
        if name == "verifier":
            out["score_verifier"] = [c.get("score") if isinstance(c, dict) else None for c in col]
            out["in_tok_verifier"] = [
                c.get("num_input_tokens", 0) if isinstance(c, dict) else 0 for c in col
            ]
            out["out_tok_verifier"] = [
                c.get("num_output_tokens", 0) if isinstance(c, dict) else 0 for c in col
            ]
    return out


def _parquet_files(cfg: BenchConfig) -> list[Path]:
    pattern = cfg.data_path(Path(cfg.data.eval_parquet_glob))
    files = sorted(pattern.parent.glob(pattern.name))
    if not files:
        raise FileNotFoundError(f"no SPROUT parquets match {cfg.data.eval_parquet_glob}")
    return files


def build_items(cfg: BenchConfig, models: ModelsConfig, rows: pd.DataFrame) -> list[BenchItem]:
    raw = _raw_answers(cfg, models, rows["id"].tolist()).set_index("id")
    items = []
    for r in rows.itertuples(index=False):
        x = raw.loc[r.id] if r.id in raw.index else None
        stored = {
            t: StoredAnswer(
                score=_num(getattr(r, f"score_{t}")),
                tokens_in=int(getattr(r, f"in_tok_{t}")),
                tokens_out=int(getattr(r, f"out_tok_{t}")),
                text=None if x is None else x.get(f"text_{t}"),
            )
            for t in cfg.tiers
        }
        if x is not None and "text_verifier" in x:
            stored["verifier"] = StoredAnswer(
                score=_num(x["score_verifier"]),
                tokens_in=int(x["in_tok_verifier"]),
                tokens_out=int(x["out_tok_verifier"]),
                text=x["text_verifier"],
            )
        items.append(
            BenchItem(
                id=r.id,
                source=r.source,
                prompt=r.prompt,
                golden_answer=None if x is None else x["golden_answer"],
                stored=stored,
            )
        )
    return items


def _num(v: object) -> float | None:
    return None if v is None or pd.isna(v) else float(v)  # type: ignore[arg-type]


def load_items(cfg: BenchConfig, models: ModelsConfig) -> list[BenchItem]:
    return build_items(cfg, models, sample_rows(cfg, load_eval_rows(cfg)))
