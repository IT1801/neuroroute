"""Load a trained LightGBM router (training/models/train_lgbm.py) and route prompts.

Used by the diagnostics (live_check, jev_eval) so they score exactly the artifact
train_lgbm saved: same encoder, same routing length, same hand features, same
calibrated heads, and the two-step knobs chosen on `selection` for a target.
"""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from training.features.features import FEATURE_NAMES, text_features
from training.features.knn import KnnIndex
from training.models.train_lgbm import ARTIFACT, HEADS, ROUTER, router_features
from training.models.train_tier import two_step_choice
from training.settings import TrainConfig


class LgbmRouter:
    def __init__(self, cfg: TrainConfig, run_id: str, target: str | None = None) -> None:
        art = joblib.load(cfg.path(cfg.output.artifacts_dir) / run_id / ARTIFACT)
        if art["hand_features"] != FEATURE_NAMES:
            raise ValueError(f"{run_id}: hand features differ from training/features/features.py")
        self.heads: dict[str, Any] = art["heads"]
        self.encoder_name: str = art["encoder"]
        self.max_len: int = art["routing_max_seq_length"]
        # Artifacts before D-022 carry no kNN index.
        self.index: KnnIndex | None = KnnIndex.from_dict(art["knn"]) if art.get("knn") else None
        self.knob: dict[str, float] | None = None
        if target is not None:
            report = json.loads(
                (cfg.path(cfg.output.runs_dir) / run_id / "report.json").read_text()
            )
            pick = report["two_step"][ROUTER]["targets"][target]
            if pick is None:
                raise ValueError(f"{run_id}: target {target} was not reachable on selection")
            self.knob = pick["knob"]
        self._enc: Any = None

    def _encoder(self) -> Any:
        if self._enc is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(1)  # one request, one thread; see train_lgbm.latency
            self._enc = SentenceTransformer(self.encoder_name, device="cpu")
            self._enc.max_seq_length = self.max_len
        return self._enc

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._encoder().encode(texts, normalize_embeddings=True))

    def probs(self, texts: pd.Series, emb: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Calibrated [P(no), P(yes)] per head. Pass cached routing embeddings to skip encoding."""
        e = self.embed(texts.tolist()) if emb is None else emb
        k = None if self.index is None else self.index.features(e)
        x = router_features(e, text_features(texts), k)
        return {h: self.heads[h].predict_proba(x) for h in HEADS}

    def route_one(self, text: str) -> tuple[int, float]:
        """Tier index (0 = T1) for one prompt, and the routing time in ms."""
        if self.knob is None:
            raise ValueError("router loaded without a target: no two-step knobs")
        t0 = time.perf_counter()
        p = self.probs(pd.Series([text]))
        choice = two_step_choice(
            p["small_suffices"][:, 1], p["medium_suffices"][:, 1], self.knob["a"], self.knob["b"]
        )[0]
        return int(choice), (time.perf_counter() - t0) * 1e3
