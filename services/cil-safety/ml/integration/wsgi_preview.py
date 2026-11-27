"""
Lightweight stdlib WSGI local preview server wrapping :class:`CILSafetyMLService`.

Author: Mehraab Singh (ML Owner)

NOTE: Intended strictly for local contract verification and smoke-testing of ML
handlers in this offline Python environment (which excludes FastAPI/Uvicorn).
Production FastAPI routers, auth, RBAC, DB persistence, audit logs, reconciliation
matching, and Docker integration belong to Tanmay (Service Owner).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Optional
import uuid
from wsgiref.simple_server import make_server

from .service_adapter import CILSafetyMLService, _envelope_error

HTTP_STATUS_TEXT: dict[int, str] = {
    200: "200 OK",
    400: "400 Bad Request",
    404: "404 Not Found",
    405: "405 Method Not Allowed",
    422: "422 Unprocessable Entity",
    500: "500 Internal Server Error",
}


def create_ml_preview_wsgi_app(
    service: Optional[CILSafetyMLService] = None,
) -> Callable[[dict[str, Any], Callable[..., Any]], Iterable[bytes]]:
    """Build a pure-stdlib WSGI callable exposing ML inference & grading routes."""
    ml_service = service or CILSafetyMLService()

    def _app(
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> Iterable[bytes]:
        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        path = str(environ.get("PATH_INFO", "/"))
        req_id = str(environ.get("HTTP_X_REQUEST_ID") or uuid.uuid4())

        def _respond(status_code: int, body: dict[str, Any]) -> list[bytes]:
            raw = (json.dumps(body, ensure_ascii=False) + "\n").encode("utf-8")
            start_response(
                HTTP_STATUS_TEXT.get(status_code, f"{status_code} Error"),
                [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(raw))),
                    ("X-Request-ID", req_id),
                ],
            )
            return [raw]

        if path == "/health":
            if method != "GET":
                return _respond(
                    405,
                    _envelope_error(
                        request_id=req_id,
                        model_version=ml_service.ae_coder.model_version,
                        latency_ms=0.0,
                        code="METHOD_NOT_ALLOWED",
                        message="Use GET for /health.",
                    ),
                )
            code, body = ml_service.health_check(request_id=req_id)
            return _respond(code, body)

        post_routes = {
            "/api/v1/ai/cil-safety/ae/code",
            "/api/v1/ai/cil-safety/ae/code/batch",
            "/api/v1/ai/cil-safety/lab/normalise",
            "/api/v1/ai/cil-safety/lab/grade",
            "/api/v1/ai/cil-safety/lab/reconcile-prepare",
        }
        if path not in post_routes:
            return _respond(
                404,
                _envelope_error(
                    request_id=req_id,
                    model_version=ml_service.ae_coder.model_version,
                    latency_ms=0.0,
                    code="NOT_FOUND",
                    message=f"Unknown ML preview route: {path}",
                ),
            )

        if method != "POST":
            return _respond(
                405,
                _envelope_error(
                    request_id=req_id,
                    model_version=ml_service.ae_coder.model_version,
                    latency_ms=0.0,
                    code="METHOD_NOT_ALLOWED",
                    message=f"Use POST for {path}.",
                ),
            )

        try:
            content_length = int(environ.get("CONTENT_LENGTH") or 0)
            raw_body = environ["wsgi.input"].read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return _respond(
                400,
                _envelope_error(
                    request_id=req_id,
                    model_version=ml_service.ae_coder.model_version,
                    latency_ms=0.0,
                    code="MALFORMED_JSON",
                    message=f"Invalid JSON request body: {exc}",
                ),
            )

        try:
            if path == "/api/v1/ai/cil-safety/ae/code":
                code, body = ml_service.handle_ae_code(payload, request_id=req_id)
            elif path == "/api/v1/ai/cil-safety/ae/code/batch":
                reqs = payload.get("requests") if isinstance(payload, dict) else payload
                code, body = ml_service.handle_ae_batch(reqs, request_id=req_id)
            elif path == "/api/v1/ai/cil-safety/lab/normalise":
                code, body = ml_service.handle_lab_normalise(payload, request_id=req_id)
            elif path == "/api/v1/ai/cil-safety/lab/grade":
                code, body = ml_service.handle_lab_grade(payload, request_id=req_id)
            else:
                rows = payload.get("records") if isinstance(payload, dict) else payload
                min_g = payload.get("min_grade") if isinstance(payload, dict) else None
                code, body = ml_service.handle_lab_reconciliation_prepare(
                    rows, min_grade=min_g, request_id=req_id
                )
            return _respond(code, body)
        except Exception:
            return _respond(
                500,
                _envelope_error(
                    request_id=req_id,
                    model_version=ml_service.ae_coder.model_version,
                    latency_ms=0.0,
                    code="INTERNAL_ML_ERROR",
                    message="Unhandled error while executing ML request.",
                ),
            )

    return _app


def serve_preview(host: str = "127.0.0.1", port: int = 8008) -> None:
    """Start local synchronous WSGI preview server for standalone ML contract verification."""
    app = create_ml_preview_wsgi_app()
    with make_server(host, port, app) as httpd:
        httpd.serve_forever()


__all__ = ["create_ml_preview_wsgi_app", "serve_preview"]
