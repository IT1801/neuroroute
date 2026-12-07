"""The trained two-head router, loaded from the neutral artifact (no training/, no pickle).

Per head: mean of the seed members' P(yes) (training SeedEnsemble), then the isotonic
calibrator, as sklearn's CalibratedClassifierCV(FrozenEstimator, method="isotonic") does
for a binary problem: p = interp(raw, x_thresholds, y_thresholds) clipped to the range.
Two-step rule: T1 if P(T1 good) >= a, else T2 if P(T2 good) >= b, else T3.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray

from neuroroute.artifacts.encoder import OnnxTextEncoder
from neuroroute.artifacts.features import (
    F32,
    KnnIndex,
    RouterTextCleaner,
    hand_features,
    router_features,
)
from neuroroute.artifacts.manifest import IsotonicMeta, Knob, RouterMeta, load_meta
from neuroroute.core.encoder import TextEncoder
from neuroroute.core.errors import ConfigError

SMALL_HEAD = "small_suffices"
MEDIUM_HEAD = "medium_suffices"
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Isotonic:
    x: F64
    y: F64

    @classmethod
    def from_meta(cls, m: IsotonicMeta) -> Isotonic:
        if not m.increasing:
            raise ConfigError("router artifact: only increasing isotonic calibration is supported")
        return cls(np.asarray(m.x, dtype=np.float64), np.asarray(m.y, dtype=np.float64))

    def __call__(self, raw: F64) -> F64:
        p = np.interp(raw, self.x, self.y)
        return np.asarray(np.clip(p, 0.0, 1.0), dtype=np.float64)


class Head:
    def __init__(self, members: list[lgb.Booster], cal: Isotonic, threads: int) -> None:
        self.members = members
        self.cal = cal
        self.threads = threads

    def raw(self, x: F32) -> F64:
        preds = [m.predict(x, num_threads=self.threads) for m in self.members]
        return np.asarray(np.mean(preds, axis=0), dtype=np.float64)

    def p_yes(self, x: F32) -> F64:
        return self.cal(self.raw(x))


def two_step_choice(p_small: F64, p_medium: F64, knob: Knob) -> NDArray[np.int64]:
    """0 = T1, 1 = T2, 2 = T3 (training/models/train_tier.py two_step_choice)."""
    return np.where(p_small >= knob.a, 0, np.where(p_medium >= knob.b, 1, 2)).astype(np.int64)


class NeutralRouter:
    def __init__(
        self, meta: RouterMeta, encoder: TextEncoder, heads: dict[str, Head], knn: KnnIndex | None
    ) -> None:
        self.meta = meta
        self.encoder = encoder
        self.heads = heads
        self.knn = knn
        self.clean = RouterTextCleaner.from_meta(meta.cleaning)

    def features(self, router_texts: list[str], emb: F32 | None = None) -> F32:
        """Model input rows for already-cleaned texts (pass `emb` to skip encoding)."""
        e = self.encoder.encode(router_texts) if emb is None else emb
        k = None if self.knn is None else self.knn.features(e)
        return router_features(e, hand_features(router_texts), k)

    def probs(self, raw_texts: list[str], emb: F32 | None = None) -> tuple[F64, F64]:
        """Calibrated (P(T1 good), P(T2 good)) for raw prompts (cleaning applied here)."""
        x = self.features([self.clean(t) for t in raw_texts], emb)
        return self.heads[SMALL_HEAD].p_yes(x), self.heads[MEDIUM_HEAD].p_yes(x)

    def clean_text(self, raw: str) -> str:
        """Raw prompt -> router_text (the text the encoder and hand features see)."""
        return self.clean(raw)

    def score(self, router_text: str, vector: F32) -> tuple[float, float]:
        """One request: (P(T1 good), P(T2 good)) from cleaned text + its (dim,) embedding."""
        x = self.features([router_text], vector.reshape(1, -1))
        return (
            float(self.heads[SMALL_HEAD].p_yes(x)[0]),
            float(self.heads[MEDIUM_HEAD].p_yes(x)[0]),
        )

    def knob(self, target: str) -> Knob:
        k = self.meta.two_step_targets.get(target)
        if k is None:
            raise ConfigError(f"router artifact has no reachable two-step target {target!r}")
        return k


def load_encoder(directory: Path, meta: RouterMeta, threads: int) -> OnnxTextEncoder:
    e = meta.encoder
    if e.pooling != "cls":
        raise ConfigError(f"router artifact: unsupported pooling {e.pooling!r}")
    return OnnxTextEncoder(
        name=e.name,
        model_path=directory / e.onnx,
        tokenizer_path=directory / e.tokenizer,
        max_seq_length=e.max_seq_length,
        do_lower_case=e.do_lower_case,
        dim=e.dim,
        threads=threads,
    )


def load_router(
    directory: Path, encoder: TextEncoder | None = None, threads: int = 1
) -> NeutralRouter:
    """Load router.json + model strings + knn.npz. Builds the ONNX encoder unless given one."""
    meta = load_meta(directory)
    heads = {
        name: Head(
            [lgb.Booster(model_str=(directory / f).read_text(encoding="utf-8")) for f in h.members],
            Isotonic.from_meta(h.calibration),
            threads,
        )
        for name, h in meta.heads.items()
    }
    if {SMALL_HEAD, MEDIUM_HEAD} - set(heads):
        raise ConfigError("router artifact must have small_suffices and medium_suffices heads")
    knn = None
    if meta.knn is not None:
        with np.load(directory / meta.knn.file) as z:
            knn = KnnIndex(
                emb=np.asarray(z["emb"], dtype=np.float32),
                values=np.asarray(z["values"], dtype=np.float32),
                ks=list(meta.knn.ks),
                chunk_rows=meta.knn.chunk_rows,
            )
    enc = encoder or load_encoder(directory, meta, threads)
    return NeutralRouter(meta, enc, heads, knn)
