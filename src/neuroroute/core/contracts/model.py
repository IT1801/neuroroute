"""ModelClient I/O: Prompt and Completion (named in docs/09 § Protocols, not yet defined there).

Messages follow the OpenAI chat-completions shape, including multimodal content parts
(text + image_url with detail), because both OpenRouter and Agent 3's ingest use it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.draft import LogprobStats, ReplayRecord


class TextPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text"] = "text"
    text: str


class ImageUrl(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str  # https:// or data: URL
    detail: Literal["low", "high", "auto"] = "auto"


class ImagePart(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["image_url"] = "image_url"
    image_url: ImageUrl


ContentPart = TextPart | ImagePart


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: str  # raw JSON string, as the model emitted it


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentPart] | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class ToolSpec(BaseModel):
    """A tool offered to the model via native function calling."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, object]


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: str  # models.yaml role, e.g. "small"; the client resolves model id and price
    model: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: Literal["auto", "none"] = "auto"
    max_tokens: int
    temperature: float
    logprobs: bool = False
    top_logprobs: int = 0
    # The user's original query text. Replay looks answers up by it (exact match).
    query_text: str
    # models.yaml SPROUT column for this role; None when SPROUT has no such model.
    sprout_column: str | None = None
    price_in_per_mtok: float
    price_out_per_mtok: float


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    usage: Usage
    usd: float
    finish_reason: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    logprob_stats: LogprobStats | None = None
    # Replay has no latency data: latency_ms is then ESTIMATED from config (latency_estimated).
    latency_ms: float | None = None
    latency_estimated: bool = False
    # The provider sent no token counts: `usage` (and so `usd`) is estimated from text length.
    usage_estimated: bool = False
    replay: ReplayRecord | None = None
