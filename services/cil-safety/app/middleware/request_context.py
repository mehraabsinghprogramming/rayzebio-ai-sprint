"""Request ID + latency middleware.

Accepts a caller-supplied X-Request-ID (if it is a sane token) or generates one,
stores it on request.state and in the logging context, echoes it in the response
header, and writes one structured access-log line per request.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.logging_config import request_id_ctx

logger = logging.getLogger("cil_safety.access")

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path or "<unmatched>"


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _SAFE_REQUEST_ID.match(incoming) else str(uuid.uuid4())
        request.state.request_id = request_id
        request.state.started_at = time.perf_counter()
        token = request_id_ctx.set(request_id)
        try:
            response = await call_next(request)
            latency_ms = round((time.perf_counter() - request.state.started_at) * 1000.0, 3)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "route": _route_template(request),
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                    "role": getattr(request.state, "role", None),
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)
