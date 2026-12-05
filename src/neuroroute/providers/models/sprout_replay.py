"""REPLAY ModelClient: answers come from SPROUT's stored per-model responses, no network.

A prompt is answered only when its query text matches a SPROUT `prompt` exactly (optionally
ignoring leading/trailing whitespace, config `replay.match_strip_outer_whitespace`) and the
role's model has a SPROUT column (models.yaml `sprout_column`). Otherwise `ReplayMiss`.

- Tokens: SPROUT's stored `num_input_tokens` / `num_output_tokens`, output capped at
  runtime.yaml `replay.max_output_tokens` (the benchmark baselines' cap) for cost and
  latency; the answer text is unchanged and the cap is recorded on `ReplayRecord`.
- Cost: those tokens x models.yaml prices for the role.
- Latency: SPROUT has none. `latency_ms` is ESTIMATED from models.yaml `latency`
  (ttft_ms + tokens_out / output_tokens_per_s) and flagged `latency_estimated=True`.
- Tools offered in the prompt are ignored: stored answers were generated without them.
- The SPROUT judge score rides along on `Completion.replay` for the verifier stand-in.

Parquet reads are blocking, so they run in a worker thread. The prompt index is built on
first use and kept on the instance (one instance per runtime; no module state).
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pyarrow.parquet as pq  # type: ignore[import-untyped]

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import ReplayRecord
from neuroroute.core.contracts.model import Completion, Prompt, Usage
from neuroroute.core.errors import ReplayMiss
from neuroroute.core.pricing import usd_for

_FIELDS = ("response", "score", "judge_response", "num_input_tokens", "num_output_tokens")


@dataclass(frozen=True)
class SproutRow:
    file: Path
    row: int  # row index within the file
    key: str
    exact: bool  # False when matched only after stripping outer whitespace


@dataclass(frozen=True)
class StoredAnswer:
    response: str
    score: float
    judge_response: str | None
    tokens_in: int
    tokens_out: int


class SproutStore:
    """Read-only index over the SPROUT parquet files."""

    def __init__(self, files: list[Path], strip_outer_whitespace: bool) -> None:
        if not files:
            raise ReplayMiss("replay: no SPROUT parquet files found")
        self.files = files
        self.strip = strip_outer_whitespace
        self._exact: dict[str, SproutRow] | None = None
        self._stripped: dict[str, SproutRow] = {}
        self._lock = threading.Lock()

    def _index(self) -> dict[str, SproutRow]:
        with self._lock:
            if self._exact is None:
                exact: dict[str, SproutRow] = {}
                for f in self.files:
                    tb = pq.read_table(f, columns=["key", "prompt"])
                    keys = tb.column("key").to_pylist()
                    for i, p in enumerate(tb.column("prompt").to_pylist()):
                        if p is None or p in exact:
                            continue
                        exact[p] = SproutRow(f, i, keys[i], exact=True)
                        self._stripped.setdefault(p.strip(), SproutRow(f, i, keys[i], exact=False))
                self._exact = exact
            return self._exact

    def find(self, text: str) -> SproutRow | None:
        hit = self._index().get(text)
        if hit is None and self.strip:
            hit = self._stripped.get(text.strip())
        return hit

    def answer(self, row: SproutRow, column: str) -> StoredAnswer:
        pf = pq.ParquetFile(row.file)
        if column not in pf.schema_arrow.names:
            raise ReplayMiss(f"replay: SPROUT has no column {column!r}")
        start = 0
        for g in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if row.row < start + n:
                tb = pf.read_row_group(g, columns=[column])
                rec = tb.column(0)[row.row - start].as_py() or {}
                vals = [rec.get(f) for f in _FIELDS]
                response, score, judge, t_in, t_out = vals
                if response is None or score is None:
                    raise ReplayMiss(f"replay: SPROUT row {row.key} has no {column} answer")
                return StoredAnswer(
                    response=str(response),
                    score=float(score),
                    judge_response=judge,
                    tokens_in=int(t_in or 0),
                    tokens_out=int(t_out or 0),
                )
            start += n
        raise ReplayMiss(f"replay: row {row.row} out of range in {row.file.name}")


class SproutReplayClient:
    name: ClassVar[str] = "sprout-replay"

    def __init__(self, store: SproutStore) -> None:
        self.store = store

    async def contains(self, text: str) -> bool:
        return await asyncio.to_thread(self.store.find, text) is not None

    async def complete(self, prompt: Prompt, ctx: Context) -> Completion:
        if prompt.sprout_column is None:
            raise ReplayMiss(f"replay: SPROUT has no stored answers from {prompt.model}")
        row = await asyncio.to_thread(self.store.find, prompt.query_text)
        if row is None:
            raise ReplayMiss(
                "replay: this query does not exactly match any SPROUT prompt; use --mode live"
            )
        ans = await asyncio.to_thread(self.store.answer, row, prompt.sprout_column)
        cap = ctx.cfg.runtime.replay.max_output_tokens
        tokens_out = min(ans.tokens_out, cap)
        usage = Usage(prompt_tokens=ans.tokens_in, completion_tokens=tokens_out)
        latency = ctx.cfg.models.role(prompt.role).latency
        return Completion(
            text=ans.response,
            model=prompt.model,
            usage=usage,
            usd=usd_for(usage, prompt.price_in_per_mtok, prompt.price_out_per_mtok),
            finish_reason="replay",
            latency_ms=latency.estimate_ms(tokens_out),
            latency_estimated=True,
            replay=ReplayRecord(
                sprout_key=row.key,
                sprout_column=prompt.sprout_column,
                score=ans.score,
                judge_response=ans.judge_response,
                matched_exactly=row.exact,
                tokens_out_stored=ans.tokens_out,
                tokens_capped=ans.tokens_out > cap,
            ),
        )


def sprout_files(sprout_dir: Path, glob: str) -> list[Path]:
    return sorted(sprout_dir.glob(glob))
