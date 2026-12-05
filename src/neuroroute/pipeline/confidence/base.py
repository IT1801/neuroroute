"""Confidence-stage protocol: the verifier (user decision: PASS/FAIL + one-sentence reason).

Contract: `verify()` never raises for a provider failure or unparseable output; it returns
a FAIL verdict with `parsed=False` and the cause as the reason (uncertainty routes up).
Each call emits a `verifier` span (meta.verifier_model), including the replay stand-in.
"""

from __future__ import annotations

from typing import ClassVar, Protocol

from neuroroute.core.context import Context
from neuroroute.core.contracts.confidence import VerifierVerdict
from neuroroute.core.contracts.draft import Draft
from neuroroute.core.contracts.ingest import IngestResult


class Verifier(Protocol):
    name: ClassVar[str]

    async def verify(
        self, query: str, ingest: IngestResult, draft: Draft, from_node: str, ctx: Context
    ) -> VerifierVerdict: ...
