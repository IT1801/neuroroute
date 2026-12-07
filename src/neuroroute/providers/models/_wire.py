"""OpenAI-compatible chat-completions wire format: request body and response parsing."""

from __future__ import annotations

import math
from typing import Any

from neuroroute.core.contracts.draft import LogprobStats
from neuroroute.core.contracts.model import Message, Prompt, ToolCall, Usage


def message_to_wire(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role}
    if isinstance(m.content, list):
        out["content"] = [p.model_dump() for p in m.content]
    else:
        out["content"] = m.content
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in m.tool_calls
        ]
    if m.tool_call_id is not None:
        out["tool_call_id"] = m.tool_call_id
    return out


def request_body(prompt: Prompt) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": prompt.model,
        "messages": [message_to_wire(m) for m in prompt.messages],
        "max_tokens": prompt.max_tokens,
        "temperature": prompt.temperature,
    }
    if prompt.logprobs:
        body["logprobs"] = True
        if prompt.top_logprobs > 0:
            body["top_logprobs"] = prompt.top_logprobs
    if prompt.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in prompt.tools
        ]
        body["tool_choice"] = prompt.tool_choice
    return body


def parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls = message.get("tool_calls") or []
    return [
        ToolCall(
            id=str(c.get("id", "")),
            name=str(c.get("function", {}).get("name", "")),
            arguments=str(c.get("function", {}).get("arguments", "") or "{}"),
        )
        for c in calls
    ]


def parse_usage(data: dict[str, Any]) -> Usage | None:
    """Token counts as billed, or None when the provider sent none (estimate instead)."""
    u = data.get("usage") or {}
    if u.get("prompt_tokens") is None and u.get("completion_tokens") is None:
        return None
    return Usage(
        prompt_tokens=int(u.get("prompt_tokens") or 0),
        completion_tokens=int(u.get("completion_tokens") or 0),
    )


def _wire_text(value: Any) -> str:
    """Every string inside a wire message (content parts, tool arguments), concatenated."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "".join(_wire_text(v) for v in value.values())
    if isinstance(value, list):
        return "".join(_wire_text(v) for v in value)
    return ""


def estimate_usage(body: dict[str, Any], output: str, chars_per_token: float) -> Usage:
    """Rough token counts from text length, used only when the provider omits usage so a
    call is never recorded as free. Callers must flag the result as estimated."""
    messages = body.get("messages", [])
    prompt_chars = sum(
        len(_wire_text(m.get("content"))) + len(_wire_text(m.get("tool_calls"))) for m in messages
    ) + len(_wire_text(body.get("tools", [])))
    return Usage(
        prompt_tokens=math.ceil(prompt_chars / chars_per_token),
        completion_tokens=math.ceil(len(output) / chars_per_token),
    )


def logprob_stats(choice: dict[str, Any], requested: bool) -> LogprobStats | None:
    """Mean / min logprob and mean top-k entropy over the generated tokens.

    Returns None when logprobs were not requested, and `available=False` when they were
    requested but the provider omitted them (docs/09: absent is not zero confidence).
    """
    if not requested:
        return None
    content = (choice.get("logprobs") or {}).get("content") or []
    lps = [float(t["logprob"]) for t in content if t.get("logprob") is not None]
    if not lps:
        return LogprobStats(mean=0.0, min=0.0, entropy_mean=0.0, n_tokens=0, available=False)
    entropies = [_entropy(t.get("top_logprobs") or []) for t in content]
    known = [h for h in entropies if h is not None]
    return LogprobStats(
        mean=sum(lps) / len(lps),
        min=min(lps),
        entropy_mean=sum(known) / len(known) if known else 0.0,
        n_tokens=len(lps),
    )


def _entropy(top: list[dict[str, Any]]) -> float | None:
    """Entropy (nats) of the top-k distribution, renormalised to sum to 1."""
    lps = [float(t["logprob"]) for t in top if t.get("logprob") is not None]
    if not lps:
        return None
    ps = [math.exp(lp) for lp in lps]
    z = sum(ps)
    if z <= 0:
        return None
    return -sum((p / z) * math.log(p / z) for p in ps if p > 0)
