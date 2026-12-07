"""Jev (TypeSafe System One) request and reply contracts, used by V2 (D-036).

One call asks several multiple-choice questions about a `state` dict and returns, per
question, the chosen option and a probability for every option.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.config import JevQuestion


class JevCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    questions: Mapping[str, JevQuestion]
    state: Mapping[str, str]


class JevAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    choice: str
    probabilities: dict[str, float]


class JevReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers: dict[str, JevAnswer]
    input_tokens: int = Field(ge=0)

    def p(self, question: str, *options: str) -> float:
        """Summed probability of `options` for `question`; KeyError if Jev skipped it."""
        probs = self.answers[question].probabilities
        return min(1.0, sum(probs.get(o, 0.0) for o in options))
