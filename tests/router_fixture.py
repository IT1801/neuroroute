"""A tiny synthetic router artifact in the neutral format (tests only; no real data)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from neuroroute.artifacts.features import HAND_FEATURES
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
from neuroroute.core.encoder import Embeddings, l2_normalise

DIM = 4
KS = [2, 3]
RUN_ID = "tiny-run"
N_KNN = len(KS) * 4 + 2


class HashEncoder:
    """Deterministic TextEncoder stand-in: a text's sha256 bytes -> unit vector."""

    name = "hash-encoder"
    dim = DIM
    max_seq_length = 8

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> Embeddings:
        self.calls.append(list(texts))
        rows = [
            np.frombuffer(hashlib.sha256(t.encode()).digest()[: DIM * 4], dtype=np.uint32)
            for t in texts
        ]
        x = np.asarray(rows, dtype=np.float64).reshape(len(texts), DIM) / 2**32 - 0.5
        return l2_normalise(x)


def write_tiny_router(directory: Path, knob98: tuple[float, float] = (0.99, 0.85)) -> Path:
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    n_features = DIM + len(HAND_FEATURES) + N_KNN
    x = rng.normal(size=(200, n_features))
    y = (x[:, 0] + x[:, DIM] > 0).astype(int)
    (directory / "heads").mkdir(parents=True, exist_ok=True)
    heads = {}
    for name in ("small_suffices", "medium_suffices"):
        files = []
        for i in range(2):
            b = lgb.train(
                {"objective": "binary", "verbose": -1, "seed": i, "num_leaves": 4},
                lgb.Dataset(x, y),
                num_boost_round=5,
            )
            rel = f"heads/{name}_{i}.txt"
            (directory / rel).write_text(b.model_to_string())
            files.append(rel)
        heads[name] = HeadMeta(
            members=files,
            calibration=IsotonicMeta(x=[0.0, 0.5, 1.0], y=[0.1, 0.5, 0.9], increasing=True),
        )
    knn_emb = l2_normalise(rng.normal(size=(10, DIM)))
    values = rng.uniform(size=(10, 4)).astype(np.float32)
    np.savez(directory / "knn.npz", emb=knn_emb, values=values)
    meta = RouterMeta(
        format=ROUTER_FORMAT,
        source_run_id=RUN_ID,
        encoder=EncoderMeta(
            name=HashEncoder.name,
            onnx="encoder/model.onnx",
            tokenizer="encoder/tokenizer.json",
            max_seq_length=8,
            do_lower_case=True,
            pooling="cls",
            dim=DIM,
            sha256={},
        ),
        cleaning=CleaningMeta(
            strip_prefixes=[r"^Answer this:\s*"],
            replace_patterns=[Pattern(pattern=r"<img>", repl="[diagram]")],
            question_first_marker="Question:",
            question_first_min_chars=30,
            max_chars=200,
        ),
        hand_features=list(HAND_FEATURES),
        knn=KnnMeta(file="knn.npz", ks=KS, chunk_rows=3),
        heads=heads,
        two_step_targets={"98%": Knob(a=knob98[0], b=knob98[1]), "100%": None},
        n_features=n_features,
    )
    (directory / "router.json").write_text(meta.model_dump_json())
    return directory
