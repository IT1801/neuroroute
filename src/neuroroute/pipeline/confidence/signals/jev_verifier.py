"""V2 verifier: Jev checks the answer with three yes/no questions in ONE call (D-036).

Questions (config/base/jev_verifier.yaml): is the answer correct, does it answer the whole
request, is it safe. Score = the `rule` combination of the three P(yes) (product); PASS
iff score >= `pass_threshold`, set on calibration answers to pass 96% of right answers.

User decisions 2026-12-07:
- every text answer at every tier; image / video answers go to the LLM vision verifier
  (Jev reads text only);
- a failed or slow Jev call (1.5 s, no retry) or an unusable reply: the LLM verifier
  (`fallback`, models.yaml `verification`) checks that answer instead;
- Jev gives no reason, so a FAIL carries an empty reason and the alert is the
  "no reason" text. The probabilities are on the verifier span.

D-008 (verifier is a different family from the generator): Jev is TypeSafe's own model,
not GPT or Llama, so it differs from every generator.
"""

from __future__ import annotations

import math
from typing import ClassVar

from neuroroute.core.config import JevConnection, JevVerifierConfig
from neuroroute.core.context import Context
from neuroroute.core.contracts.confidence import VerifierVerdict
from neuroroute.core.contracts.draft import Draft
from neuroroute.core.contracts.enums import SpanKind, VerdictLabel
from neuroroute.core.contracts.ingest import IngestResult
from neuroroute.core.contracts.jev import JevCall, JevReply
from neuroroute.core.errors import ProviderError
from neuroroute.core.log import get_logger, log_event
from neuroroute.pipeline._jev import call_jev
from neuroroute.pipeline.confidence.base import Verifier
from neuroroute.providers.jev.base import JevClient

log = get_logger(__name__)
YES = "yes"


CORRECT_QUESTION = "answer_correct"


def combine(rule: str, p_yes: dict[str, float]) -> float:
    if rule == "product":
        return math.prod(p_yes.values())
    if rule == "min":
        return min(p_yes.values())
    return p_yes[CORRECT_QUESTION]  # correct_only


class JevVerifier:
    name: ClassVar[str] = "jev-verifier"

    def __init__(
        self, client: JevClient, cfg: JevVerifierConfig, conn: JevConnection, fallback: Verifier
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.conn = conn
        self.fallback = fallback

    async def verify(
        self, query: str, ingest: IngestResult, draft: Draft, from_node: str, ctx: Context
    ) -> VerifierVerdict:
        if ingest.is_vision or draft.error is not None:
            return await self.fallback.verify(query, ingest, draft, from_node, ctx)
        pc = self.cfg.pipeline
        verdict: dict[str, VerdictLabel] = {}

        def annotate(reply: JevReply) -> dict[str, object]:
            score = self._score(reply)
            verdict["label"] = (
                VerdictLabel.PASS if score >= pc.pass_threshold else VerdictLabel.FAIL
            )
            return {"score": score, "label": verdict["label"].value}

        try:
            await call_jev(
                self.client,
                JevCall(
                    model=self.cfg.model,
                    questions=self.cfg.questions,
                    state={"request": query, "answer": draft.text},
                ),
                ctx,
                kind=SpanKind.VERIFIER,
                node="verifier",
                from_=[from_node],
                timeout_ms=pc.timeout_ms,
                price_in_per_mtok=self.conn.price_in_per_mtok,
                verifier_model=self.cfg.model,
                rule=pc.rule,
                threshold=pc.pass_threshold,
                annotate=annotate,
            )
        except ProviderError as e:
            log_event(
                log,
                "jev_verifier_fallback",
                request_id=ctx.request_id,
                error=f"{type(e).__name__}: {e}",
            )
            return await self.fallback.verify(query, ingest, draft, from_node, ctx)
        return VerifierVerdict(label=verdict["label"], reason="", verifier_model=self.cfg.model)

    def _score(self, reply: JevReply) -> float:
        try:
            p = {q: reply.p(q, YES) for q in self.cfg.questions}
        except KeyError as e:
            raise ProviderError(f"jev reply has no {e} answer") from e
        return combine(self.cfg.pipeline.rule, p)
