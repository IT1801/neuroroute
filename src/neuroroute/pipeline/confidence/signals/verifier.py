"""LIVE verifier: a cross-family model judges the draft PASS or FAIL (D-008, user decision).

Mapping (models.yaml `verification`): T1 answers (llama) -> gpt-4o-mini; T2/T3 answers
(gpt) -> llama-3.3-70b; image/video answers -> llama-4-maverick, which receives the images.
Prompt wording lives in models.yaml `verification.system_prompt` / `user_template`.

Output parsing: the first JSON object with a "verdict" of PASS/FAIL; failing that, a bare
PASS/FAIL word. Anything else is FAIL with parsed=False (`unparseable_is_fail`).
"""

from __future__ import annotations

import json
import re
from typing import ClassVar

from neuroroute.core.context import Context
from neuroroute.core.contracts.confidence import VerifierVerdict
from neuroroute.core.contracts.draft import Draft
from neuroroute.core.contracts.enums import SpanKind, VerdictLabel
from neuroroute.core.contracts.ingest import IngestResult
from neuroroute.core.contracts.model import (
    ContentPart,
    ImagePart,
    ImageUrl,
    Message,
    Prompt,
    TextPart,
)
from neuroroute.core.errors import ProviderError
from neuroroute.pipeline.executor.nodes.model import call_model
from neuroroute.providers.models.base import ModelClient

_JSON_OBJ = re.compile(r"\{.*?\}", re.DOTALL)
_WORD = re.compile(r"\b(PASS|FAIL)\b")


def parse_verdict(raw: str) -> tuple[VerdictLabel, str] | None:
    for m in _JSON_OBJ.finditer(raw):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            label = str(obj.get("verdict", "")).strip().upper()
            if label in VerdictLabel.__members__:
                return VerdictLabel(label), str(obj.get("reason", "")).strip()
    words = _WORD.findall(raw.upper())
    if len(set(words)) == 1:
        return VerdictLabel(words[0]), raw.strip()
    return None


class ModelVerifier:
    name: ClassVar[str] = "cross-family-verifier"

    def __init__(self, models: ModelClient) -> None:
        self.models = models

    async def verify(
        self, query: str, ingest: IngestResult, draft: Draft, from_node: str, ctx: Context
    ) -> VerifierVerdict:
        v = ctx.cfg.models.verification
        role_name = v.vision_role if ingest.is_vision else v.by_generator_role[draft.role]
        role = ctx.cfg.models.role(role_name)
        if draft.error is not None:
            return VerifierVerdict(
                label=VerdictLabel.FAIL,
                reason=f"no answer to verify: {draft.error}",
                verifier_model=role.model,
                parsed=False,
            )
        text = v.user_template.format(question=query, answer=draft.text)
        content: str | list[ContentPart] = text
        if ingest.is_vision:
            content = [
                TextPart(text=text),
                *[ImagePart(image_url=ImageUrl(url=i.data_url)) for i in ingest.images],
            ]
        prompt = Prompt(
            role=role_name,
            model=role.model,
            messages=[
                Message(role="system", content=v.system_prompt),
                Message(role="user", content=content),
            ],
            tool_choice="none",
            max_tokens=v.max_tokens,
            temperature=v.temperature,
            query_text=query,
            sprout_column=None,
            price_in_per_mtok=role.price_in_per_mtok,
            price_out_per_mtok=role.price_out_per_mtok,
        )
        try:
            c = await call_model(
                self.models,
                prompt,
                ctx,
                kind=SpanKind.VERIFIER,
                node="verifier",
                from_=[from_node],
                timeout_ms=role.timeout_ms,
                verifier_model=role.model,
            )
        except ProviderError as e:
            return VerifierVerdict(
                label=VerdictLabel.FAIL,
                reason=f"verifier unavailable ({type(e).__name__}: {e})",
                verifier_model=role.model,
                parsed=False,
            )
        parsed = parse_verdict(c.text)
        if parsed is None:
            label = VerdictLabel.FAIL if v.unparseable_is_fail else VerdictLabel.PASS
            return VerifierVerdict(
                label=label,
                reason=f"verifier output unparseable: {c.text[:200]!r}",
                verifier_model=role.model,
                parsed=False,
            )
        label, reason = parsed
        return VerifierVerdict(label=label, reason=reason, verifier_model=role.model)
