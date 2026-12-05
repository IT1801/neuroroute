"""Stage 1 contracts: Request and Attachment (docs/09 § Stage 1)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.enums import Modality


class Attachment(BaseModel):
    model_config = ConfigDict(frozen=True)

    modality: Modality
    uri: str | None = None
    data_b64: str | None = None
    mime: str


class Request(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # "r_" + ULID
    text: str
    attachments: list[Attachment] = Field(default_factory=list)
    modality: frozenset[Modality] = frozenset({Modality.TEXT})
    received_at: float  # epoch ms
    client_hints: dict[str, str] = Field(default_factory=dict)
    # docs/09 has this required; no tokenizer is wired yet, so it defaults to 0 (unknown).
    token_count: int = 0
