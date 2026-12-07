"""LIVE ModelClient: OpenRouter's OpenAI-compatible chat completions over httpx.

One HTTP call per `complete()`. No retries and no spans here (the calling node owns both,
see base.py). Pass an `httpx.AsyncClient` built with the cassette transport so every call
can be recorded and replayed (docs/06 Rule 7).
"""

from __future__ import annotations

from typing import Any, ClassVar

import httpx

from neuroroute.core.context import Context
from neuroroute.core.contracts.model import Completion, Prompt
from neuroroute.core.errors import AuthError, ProviderError, RateLimitError, TimeoutError_
from neuroroute.core.pricing import usd_for
from neuroroute.providers.models._wire import (
    estimate_usage,
    logprob_stats,
    parse_tool_calls,
    parse_usage,
    request_body,
)

_HTTP_TOO_MANY = 429
_HTTP_AUTH = (401, 403)
_HTTP_SERVER = 500
_HTTP_CLIENT = 400


class OpenRouterClient:
    name: ClassVar[str] = "openrouter"

    def __init__(
        self, http: httpx.AsyncClient, api_key: str, *, usage_chars_per_token: float
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._chars_per_token = usage_chars_per_token

    async def complete(self, prompt: Prompt, ctx: Context) -> Completion:
        body = request_body(prompt)
        try:
            r = await self._http.post(
                "chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except httpx.TimeoutException as e:
            raise TimeoutError_(f"openrouter timeout: {e}") from e
        except httpx.TransportError as e:
            raise ProviderError(f"openrouter transport error: {e}") from e
        _raise_for_status(r)
        try:
            data: dict[str, Any] = r.json()
        except ValueError as e:
            raise ProviderError(f"openrouter returned non-JSON: {r.text[:200]}") from e
        if "error" in data:
            raise ProviderError(f"openrouter error: {data['error']}")
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("openrouter returned no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        tool_calls = parse_tool_calls(message)
        usage = parse_usage(data)
        estimated = usage is None
        if usage is None:
            out = text + "".join(t.name + t.arguments for t in tool_calls)
            usage = estimate_usage(body, out, self._chars_per_token)
        return Completion(
            text=text,
            model=str(data.get("model") or prompt.model),
            usage=usage,
            usd=usd_for(usage, prompt.price_in_per_mtok, prompt.price_out_per_mtok),
            finish_reason=str(choice.get("finish_reason") or "unknown"),
            tool_calls=tool_calls,
            logprob_stats=logprob_stats(choice, prompt.logprobs),
            usage_estimated=estimated,
        )


def _raise_for_status(r: httpx.Response) -> None:
    if r.status_code < _HTTP_CLIENT:
        return
    detail = r.text[:300]
    if r.status_code == _HTTP_TOO_MANY:
        raise RateLimitError(f"openrouter 429: {detail}")
    if r.status_code in _HTTP_AUTH:
        raise AuthError(f"openrouter {r.status_code}: {detail}")
    if r.status_code >= _HTTP_SERVER:
        raise ProviderError(f"openrouter {r.status_code}: {detail}")
    raise ProviderError(f"openrouter {r.status_code}: {detail}", retryable=False)
