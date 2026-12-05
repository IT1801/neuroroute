"""Scripted ModelClient for tests and for building without a provider (docs/11).

Responses are keyed by (role, query_text); a callable may be supplied for anything
more dynamic. Every call is recorded in `calls` for assertions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

from neuroroute.core.context import Context
from neuroroute.core.contracts.model import Completion, Prompt, Usage
from neuroroute.core.errors import ProviderError
from neuroroute.core.pricing import usd_for

Responder = Callable[[Prompt], Completion | str | Exception]


class FakeModelClient:
    name: ClassVar[str] = "fake"

    def __init__(
        self,
        responses: dict[tuple[str, str], str | Exception] | None = None,
        responder: Responder | None = None,
        default: str | Exception | None = None,
    ) -> None:
        self.responses = responses or {}
        self.responder = responder
        self.default = default
        self.calls: list[Prompt] = []

    async def complete(self, prompt: Prompt, ctx: Context) -> Completion:
        self.calls.append(prompt)
        out: Completion | str | Exception | None
        if self.responder is not None:
            out = self.responder(prompt)
        else:
            out = self.responses.get((prompt.role, prompt.query_text), self.default)
        if out is None:
            raise ProviderError(f"fake: no response for role={prompt.role}", retryable=False)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, Completion):
            return out
        usage = Usage(
            prompt_tokens=len(prompt.query_text.split()), completion_tokens=len(out.split())
        )
        return Completion(
            text=out,
            model=prompt.model,
            usage=usage,
            usd=usd_for(usage, prompt.price_in_per_mtok, prompt.price_out_per_mtok),
            finish_reason="stop",
        )
