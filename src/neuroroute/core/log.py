"""Structured logging: one JSON object per line (docs/06 Rule 9).

stdlib logging with a JSON formatter, so no extra dependency. Use `log_event`:

    log_event(log, "tier_selected", request_id=ctx.request_id, tier="T2", rule=3)
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

_FIELDS = "_nr_fields"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": record.created,
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        out.update(getattr(record, _FIELDS, {}))
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure(level: str) -> None:
    """Install the JSON handler on the `neuroroute` logger (stderr). Idempotent."""
    root = logging.getLogger("neuroroute")
    root.setLevel(level.upper())
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        root.addHandler(h)
        root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(
    log: logging.Logger,
    event: str,
    level: int = logging.INFO,
    exc: BaseException | None = None,
    **fields: Any,
) -> None:
    """One JSON line. Pass `exc` to include its stack trace (field `exc`)."""
    log.log(level, event, exc_info=exc, extra={_FIELDS: fields})
