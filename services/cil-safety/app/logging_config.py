"""Structured JSON logging.

Rules (from the sprint brief): JSON lines only, no print(), every line carries the
X-Request-ID, and no subject identifiers or free-text clinical narratives. Request
logs therefore record the *route template* (e.g. /subjects/{usubjid}/timeline),
never the raw path, and never request bodies.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Only these extra attributes are emitted. Anything else passed via `extra` is dropped,
# which keeps accidental PII (usubjid, verbatim, ...) out of the logs.
_ALLOWED_EXTRA = {
    "method",
    "route",
    "status_code",
    "latency_ms",
    "role",
    "event",
    "count",
    "error_code",
    "rows",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx.get(),
        }
        for key in _ALLOWED_EXTRA:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            # Exception type only; no traceback text, which can embed request data.
            payload["exception_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, default=str)


class _StdoutHandler(logging.StreamHandler):
    """Always writes to the *current* sys.stdout (works with test capture and reloads)."""

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, _value) -> None:
        pass


def configure_logging(level: str = "INFO") -> None:
    handler = _StdoutHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # uvicorn's access log prints raw paths (which contain USUBJIDs); our middleware
    # logs the templated route instead, so silence it.
    logging.getLogger("uvicorn.access").disabled = True
    # HTTP client libraries log full URLs; keep them quiet for the same reason.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = [handler]
        logging.getLogger(name).propagate = False
