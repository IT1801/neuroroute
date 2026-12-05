"""Price lookup (docs/05 § Cost accounting). Prices come from models.yaml, never code."""

from __future__ import annotations

from neuroroute.core.contracts.model import Usage

_PER_MTOK = 1e6


def usd_for(usage: Usage, price_in_per_mtok: float, price_out_per_mtok: float) -> float:
    return (
        usage.prompt_tokens / _PER_MTOK * price_in_per_mtok
        + usage.completion_tokens / _PER_MTOK * price_out_per_mtok
    )
