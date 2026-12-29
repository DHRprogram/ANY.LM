"""Structured logging setup (Phase 7).

Two output formats:

* ``text`` (default) — human-readable, as before:
  ``17:22:31 [INFO] arena_bridge.server.routes: message_request``
* ``json`` — one JSON object per line for log shippers/tests:
  ``{"timestamp": "...", "level": "INFO", "logger": "...",
     "message": "message_request", "event": "message_request", ...}``

Callers emit structured events with :func:`log_event`, attaching
fields via ``extra=``; the JSON formatter lifts any non-standard
record attributes into the emitted object.

**Privacy rule:** log metadata only (model ids, char counts, token
estimates, durations). Never log prompt text, tool results, or
cookie/token values.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

# Attributes that already exist on every LogRecord — extras are
# everything else a caller attached via ``extra=``.
_STANDARD_RECORD_KEYS = {
    "name", "msg", "args", "levelname", "levelno", "pathname",
    "filename", "module", "exc_info", "exc_text", "stack_info",
    "lineno", "funcName", "created", "mimetype", "threadName",
    "thread", "processName", "process", "message", "taskName",
    "msecs", "relativeCreated", "asctime",
}

# Keys that cannot be passed through ``extra=`` (they would collide
# with LogRecord attributes and raise) — silently dropped by log_event.
# ("event" itself is allowed: it is not a LogRecord attribute.)
_RESERVED_EXTRA_KEYS = frozenset(_STANDARD_RECORD_KEYS)


class JsonFormatter(logging.Formatter):
    """Render each record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_RECORD_KEYS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def log_event(
    logger: logging.Logger,
    level: int | str,
    event: str,
    **fields: Any,
) -> None:
    """Emit ``event`` as the message, with structured ``fields``.

    Args:
        logger: Target logger.
        level: Logging level (name like ``"info"`` or int constant).
        event: Short event name, e.g. ``"message_request"``.  Becomes
            the log message and the ``event`` field in JSON output.
        **fields: Metadata (model, chars, duration_ms, …).  Reserved
            LogRecord attribute names are dropped.  Never pass prompt
            text, tool output, or credentials.
    """
    numeric = getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level
    safe = {k: v for k, v in fields.items() if k not in _RESERVED_EXTRA_KEYS}
    logger.log(numeric, event, extra={"event": event, **safe})


def setup_logging(
    level: str = "info",
    *,
    json_format: bool = False,
    stream: Any = None,
) -> None:
    """Configure the root logger.

    Args:
        level: Level name (``debug``/``info``/``warning``/``error``).
        json_format: Emit one JSON object per line instead of text.
        stream: Output stream (defaults to stderr).
    """
    numeric = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(stream or sys.stderr)
    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(numeric)
