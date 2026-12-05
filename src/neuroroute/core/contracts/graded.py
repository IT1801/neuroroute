"""Graded[T]: every estimator output carries its confidence (docs/09 § Graded values)."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class Graded(BaseModel, Generic[T]):
    model_config = ConfigDict(frozen=True)

    value: T
    confidence: float = Field(ge=0.0, le=1.0)
