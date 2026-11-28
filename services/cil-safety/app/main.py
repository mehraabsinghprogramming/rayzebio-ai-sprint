"""CIL clinical safety intelligence service (FastAPI).

Run locally:  cd services/cil-safety && uvicorn app.main:app --reload
Swagger UI:   http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import routes_clinical, routes_core, routes_review
from app.api.envelope import ApiError, fail
from app.audit import log as audit
from app.config import API_PREFIX, CONTRACT_VERSION, Settings, load_settings
from app.database.connection import init_db, transaction
from app.database.loader import is_loaded, load_study
from app.logging_config import configure_logging
from app.middleware.request_context import RequestContextMiddleware
from app.ml_gateway import MLGateway

logger = logging.getLogger("cil_safety")

_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 401: "UNAUTHORIZED", 403: "FORBIDDEN"}


def _clean_validation_errors(exc: RequestValidationError) -> list[dict]:
    """Field, message and type only: never echo the submitted input (may be clinical text)."""
    out = []
    for e in exc.errors():
        loc = [str(p) for p in e.get("loc", []) if p != "body"]
        out.append({"field": ".".join(loc) or "body", "message": e.get("msg", "invalid"), "type": e.get("type")})
    return out


def create_app(settings: Optional[Settings] = None, ml: Optional[MLGateway] = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        init_db(settings.database_path)
        app.state.ml = ml or MLGateway()
        if settings.load_data_on_startup:
            with transaction(settings.database_path) as conn:
                if not is_loaded(conn):
                    summary = load_study(conn, app.state.ml, settings.data_dir, settings.fixtures_dir,
                                         settings.reconciliation_window_days)
                    audit.record(conn, request_id="startup", actor="system", actor_role="SYSTEM",
                                 action="DATA_LOADED", entity_type="study", entity_id="RZ-SIM-001",
                                 new_value=summary)
        logger.info("service started", extra={"event": "startup"})
        yield

    app = FastAPI(
        title="CIL Clinical Safety Intelligence API",
        version=CONTRACT_VERSION,
        description=(
            "Team B decision-support prototype for a FICTIONAL radiopharmaceutical study (RZ-SIM-001). "
            "Not a clinical diagnosis tool or medical device. All data is synthetic."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return fail(request, exc.status_code, exc.code, exc.message, details=exc.details, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        return fail(request, 422, "VALIDATION_ERROR", "Request validation failed.",
                    details=_clean_validation_errors(exc))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
        message = "Resource not found." if exc.status_code == 404 else str(exc.detail)
        return fail(request, exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        logger.error("unhandled error", exc_info=exc, extra={"error_code": "INTERNAL_ERROR"})
        return fail(request, 500, "INTERNAL_ERROR", "An internal error occurred.")

    for module in (routes_core, routes_clinical, routes_review):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


app = create_app()
