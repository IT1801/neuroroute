"""Structured JSONL logging (docs/11 telemetry/logging.py).

Implemented in core/log.py so pipeline stages, which may import only core/, can log too.
"""

from neuroroute.core.log import JsonFormatter, configure, get_logger, log_event

__all__ = ["JsonFormatter", "configure", "get_logger", "log_event"]
