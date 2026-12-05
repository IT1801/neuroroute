"""Cassette store: one JSON file per recorded HTTP exchange (docs/06 Rule 7).

Key = sha256(method, URL, body). Headers are not part of the key and the Authorization
header is never stored.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel


class CassetteMode(StrEnum):
    RECORD = "record"  # call upstream, store the response
    REPLAY = "replay"  # never call upstream; a missing cassette is an error
    OFF = "off"  # call upstream, store nothing


class Recording(BaseModel):
    status: int
    content_type: str
    body: str


def cassette_key(method: str, url: str, body: bytes) -> str:
    h = hashlib.sha256()
    h.update(method.upper().encode())
    h.update(b"\n")
    h.update(url.encode())
    h.update(b"\n")
    h.update(body)
    return h.hexdigest()


class CassetteStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def load(self, key: str) -> Recording | None:
        p = self.path(key)
        if not p.exists():
            return None
        return Recording.model_validate(json.loads(p.read_text(encoding="utf-8")))

    def save(self, key: str, rec: Recording) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path(key).write_text(rec.model_dump_json(indent=1), encoding="utf-8")
