"""Nearest-neighbour outcome features (D-022).

Similar prompts tend to be similarly hard. For a prompt, take the k most similar TRAIN
prompts by routing embedding (cosine) and, per k in `knn.ks`, the mean T1 / T2 / T3
pass and mean `difficulty_frac` over them, plus the top-1 similarity and the mean
similarity of the smallest k.

Train rows use leave-one-out neighbours (never themselves). Every other row, at
training or serving time, searches all train rows. The index ships inside the router
artifact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from training.settings import TrainConfig

# Neighbour targets, in feature order.
TARGETS = ("T1", "T2", "T3", "difficulty_frac")


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def feature_names(ks: list[int]) -> list[str]:
    names = [f"nn{k}_{t}" for k in ks for t in TARGETS]
    return names + ["nn_sim_top1", f"nn{min(ks)}_sim_mean"]


def neighbour_values(df: pd.DataFrame, cfg: TrainConfig) -> np.ndarray:
    """Per-row outcomes a neighbour contributes, columns in TARGETS order."""
    thr = cfg.labels.sufficient_score
    passes = [(df[f"score_{t}"].fillna(0.0) >= thr).astype(float) for t in cfg.labels.tiers]
    return np.column_stack([*passes, df["difficulty_frac"].astype(float)]).astype(np.float32)


@dataclass
class KnnIndex:
    emb: np.ndarray  # train routing embeddings, L2-normalized
    values: np.ndarray  # neighbour_values of the same rows
    ks: list[int]
    chunk_rows: int

    @property
    def names(self) -> list[str]:
        return feature_names(self.ks)

    def features(self, q: np.ndarray, leave_one_out: bool = False) -> np.ndarray:
        """kNN features for query rows. `leave_one_out`: q IS the index, row i skips itself."""
        q = normalize(q)
        if leave_one_out and len(q) != len(self.emb):
            raise ValueError("leave_one_out needs the query to be the index itself")
        kmax = max(self.ks)
        out = np.empty((len(q), len(self.names)), dtype=np.float32)
        for start in range(0, len(q), self.chunk_rows):
            sims = q[start : start + self.chunk_rows] @ self.emb.T
            if leave_one_out:
                rows = np.arange(sims.shape[0])
                sims[rows, start + rows] = -np.inf
            top = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
            top_sims = np.take_along_axis(sims, top, axis=1)
            order = np.argsort(-top_sims, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            top_sims = np.take_along_axis(top_sims, order, axis=1)
            cols = [self.values[top[:, :k]].mean(axis=1) for k in self.ks]
            out[start : start + self.chunk_rows] = np.hstack(
                [*cols, top_sims[:, :1], top_sims[:, : min(self.ks)].mean(axis=1, keepdims=True)]
            )
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "emb": self.emb,
            "values": self.values,
            "ks": self.ks,
            "chunk_rows": self.chunk_rows,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> KnnIndex:
        return cls(
            emb=d["emb"], values=d["values"], ks=list(d["ks"]), chunk_rows=int(d["chunk_rows"])
        )  # type: ignore[arg-type]


def build_index(cfg: TrainConfig, train_emb: np.ndarray, train_df: pd.DataFrame) -> KnnIndex:
    return KnnIndex(
        emb=normalize(train_emb),
        values=neighbour_values(train_df, cfg),
        ks=list(cfg.knn.ks),
        chunk_rows=cfg.knn.chunk_rows,
    )
