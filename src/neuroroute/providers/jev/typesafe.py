"""TypeSafe's System One API: POST {base_url} {"model", "questions", "state"} (D-036)."""

from __future__ import annotations

from typing import Any, ClassVar

import httpx
from pydantic import ValidationError

from neuroroute.core.contracts.jev import JevAnswer, JevCall, JevReply
from neuroroute.core.errors import AuthError, ProviderError, RateLimitError, TimeoutError_

_HTTP_CLIENT = 400
_HTTP_SERVER = 500
_HTTP_TOO_MANY = 429
_HTTP_AUTH = (401, 403)


class TypeSafeJevClient:
    name: ClassVar[str] = "typesafe-jev"

    def __init__(self, http: httpx.AsyncClient, url: str, api_key: str) -> None:
        self.http = http
        self.url = url
        self._key = api_key

    async def warm_up(self, url: str) -> None:
        """Open the connection (TLS) before the first request; GET is not billed. Raises
        ProviderError on failure; the caller decides whether that matters."""
        try:
            r = await self.http.get(url, headers={"Authorization": f"Bearer {self._key}"})
        except httpx.HTTPError as e:
            raise ProviderError(f"jev warm-up failed: {type(e).__name__}: {e}") from e
        _raise_for_status(r)

    async def ask(self, call: JevCall) -> JevReply:
        body = {
            "model": call.model,
            "questions": {k: q.model_dump() for k, q in call.questions.items()},
            "state": dict(call.state),
        }
        try:
            r = await self.http.post(
                self.url, json=body, headers={"Authorization": f"Bearer {self._key}"}
            )
        except httpx.TimeoutException as e:
            raise TimeoutError_(f"jev timeout: {e}") from e
        except httpx.TransportError as e:
            raise ProviderError(f"jev transport error: {e}") from e
        _raise_for_status(r)
        try:
            data: Any = r.json()
        except ValueError as e:
            raise ProviderError(f"jev returned non-JSON: {r.text[:200]}") from e
        answers = data.get("answers") if isinstance(data, dict) else None
        if not isinstance(answers, dict):
            raise ProviderError(f"jev returned no answers: {str(data)[:200]}")
        missing = set(call.questions) - set(answers)
        if missing:
            raise ProviderError(f"jev skipped questions {sorted(missing)}")
        try:
            parsed = {
                q: JevAnswer(choice=str(a["choice"]), probabilities=a["probabilities"])
                for q, a in answers.items()
                if q in call.questions
            }
        except (KeyError, TypeError, ValidationError) as e:
            raise ProviderError(f"jev answer malformed: {e}") from e
        usage = data.get("usage") or {}
        return JevReply(answers=parsed, input_tokens=int(usage.get("input_tokens") or 0))


def _raise_for_status(r: httpx.Response) -> None:
    if r.status_code < _HTTP_CLIENT:
        return
    detail = r.text[:200]
    if r.status_code == _HTTP_TOO_MANY:
        raise RateLimitError(f"jev 429: {detail}")
    if r.status_code in _HTTP_AUTH:
        raise AuthError(f"jev {r.status_code}: {detail}")
    if r.status_code >= _HTTP_SERVER:
        raise ProviderError(f"jev {r.status_code}: {detail}")
    raise ProviderError(f"jev {r.status_code}: {detail}", retryable=False)
