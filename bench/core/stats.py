"""Percentile-bootstrap confidence intervals (docs/08: CIs, not point estimates)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict

# A statistic over the last axis of a 2-D array of resamples, e.g. `lambda a: a.mean(-1)`.
Stat = Callable[[np.ndarray], np.ndarray]


class Estimate(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float | None
    lo: float | None
    hi: float | None


def mean_stat(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=-1)


def pct_stat(q: float) -> Stat:
    def f(a: np.ndarray) -> np.ndarray:
        return np.percentile(a, q, axis=-1)

    return f


def bootstrap(values: np.ndarray, stat: Stat, resamples: int, seed: int, level: float) -> Estimate:
    """Point value and percentile CI of `stat` over i.i.d. item resamples.

    Empty input gives all-None. Deterministic for a given seed.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return Estimate(value=None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(resamples, v.size))
    boot = stat(v[idx])
    a = (1 - level) / 2
    return Estimate(
        value=float(stat(v[None, :])[0]),
        lo=float(np.quantile(boot, a)),
        hi=float(np.quantile(boot, 1 - a)),
    )


def paired_delta(a: np.ndarray, b: np.ndarray, resamples: int, seed: int, level: float) -> Estimate:
    """mean(a) - mean(b) over the same items, resampling items jointly."""
    return bootstrap(np.asarray(a, float) - np.asarray(b, float), mean_stat, resamples, seed, level)
