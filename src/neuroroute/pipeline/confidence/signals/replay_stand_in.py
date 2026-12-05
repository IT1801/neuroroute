"""REPLAY verifier STAND-IN (user decision). Not a verifier: it reads SPROUT's stored score.

PASS iff the replayed answer's SPROUT judge score >= thresholds.yaml
`replay_verifier.sufficient_score` (0.8, same as training's labels.sufficient_score).
Reason: "replay stand-in: SPROUT judge score X". The verdict has `stand_in=True` and the
span carries meta.stand_in=true plus the verifier the live run would have used, so the
trace can never be mistaken for a real verification.
"""

from __future__ import annotations

from typing import ClassVar

from neuroroute.core.context import Context
from neuroroute.core.contracts.confidence import VerifierVerdict
from neuroroute.core.contracts.draft import Draft
from neuroroute.core.contracts.enums import SpanKind, VerdictLabel
from neuroroute.core.contracts.ingest import IngestResult

STAND_IN_MODEL = "replay-stand-in:sprout-judge-score"


class ReplayStandInVerifier:
    name: ClassVar[str] = "replay-stand-in"

    async def verify(
        self, query: str, ingest: IngestResult, draft: Draft, from_node: str, ctx: Context
    ) -> VerifierVerdict:
        v = ctx.cfg.models.verification
        live_role = v.vision_role if ingest.is_vision else v.by_generator_role[draft.role]
        would_be = ctx.cfg.models.role(live_role).model
        threshold = ctx.cfg.thresholds.replay_verifier.sufficient_score
        async with ctx.span(
            SpanKind.VERIFIER,
            STAND_IN_MODEL,
            node="verifier",
            from_=[from_node],
            verifier_model=STAND_IN_MODEL,
            stand_in=True,
            live_verifier_model=would_be,
            threshold=threshold,
        ) as sp:
            if draft.error is not None or draft.replay is None:
                reason = f"replay stand-in: no stored answer to score ({draft.error})"
                sp.meta["label"] = VerdictLabel.FAIL.value
                return VerifierVerdict(
                    label=VerdictLabel.FAIL,
                    reason=reason,
                    verifier_model=STAND_IN_MODEL,
                    stand_in=True,
                    parsed=False,
                )
            score = draft.replay.score
            label = VerdictLabel.PASS if score >= threshold else VerdictLabel.FAIL
            sp.meta["label"] = label.value
            sp.meta["sprout_score"] = score
            return VerifierVerdict(
                label=label,
                reason=f"replay stand-in: SPROUT judge score {score:g}",
                verifier_model=STAND_IN_MODEL,
                stand_in=True,
            )
