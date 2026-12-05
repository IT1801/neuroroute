"""ULID generation without a dependency: 48-bit ms timestamp + 80 random bits, Crockford base32."""

from __future__ import annotations

import secrets
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_CHARS = 26
_BITS_PER_CHAR = 5
_RANDOM_BYTES = 10
_TS_SHIFT = 80


def ulid(now_ms: int | None = None) -> str:
    ts = int(time.time() * 1e3) if now_ms is None else now_ms
    value = (ts << _TS_SHIFT) | int.from_bytes(secrets.token_bytes(_RANDOM_BYTES), "big")
    out = []
    for _ in range(_ULID_CHARS):
        out.append(_ALPHABET[value & 0x1F])
        value >>= _BITS_PER_CHAR
    return "".join(reversed(out))


def request_id() -> str:
    return f"r_{ulid()}"


def span_id() -> str:
    return f"s_{ulid()}"


def trace_id() -> str:
    return f"t_{ulid()}"
