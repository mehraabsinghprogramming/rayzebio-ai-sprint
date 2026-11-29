"""Shared response envelope: every success and error body uses this shape.

    {"success": bool, "data": {...} | null, "error": {...} | null,
     "meta": {"request_id": str, "model_version": str, "latency_ms": float}}

Errors carry `code` and `message` (optionally `details`), never stack traces.
"""

from __future__ import annotations

import math
import time
from typing import Any, Generic, Optional, TypeVar

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

T = TypeVar("T")

MAX_PAGE_SIZE = 100


class Meta(BaseModel):
    request_id: str
    model_version: str
    latency_ms: float = Field(ge=0.0)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]] = Field(default_factory=list)


class Envelope(BaseModel, Generic[T]):
    success: bool
    data: Optional[T] = None
    error: Optional[ErrorBody] = None
    meta: Meta


class Page(BaseModel, Generic[T]):
    items: list[T]
    page: int
    page_size: int
    total: int
    total_pages: int


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def latency_of(request: Request) -> float:
    started = getattr(request.state, "started_at", None)
    if started is None:
        return 0.0
    return round(max((time.perf_counter() - started) * 1000.0, 0.0), 3)


def model_version_of(request: Request) -> str:
    gateway = getattr(request.app.state, "ml", None)
    return gateway.model_version if gateway is not None else "unavailable"


def build_meta(request: Request, model_version: str | None = None) -> dict[str, Any]:
    return {
        "request_id": request_id_of(request),
        "model_version": model_version or model_version_of(request),
        "latency_ms": latency_of(request),
    }


def ok(request: Request, data: Any, *, model_version: str | None = None, status_code: int = 200) -> JSONResponse:
    body = {"success": True, "data": data, "error": None, "meta": build_meta(request, model_version)}
    return JSONResponse(status_code=status_code, content=body)


def fail(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[dict[str, Any]] | None = None,
    model_version: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = {
        "success": False,
        "data": None,
        "error": {"code": code, "message": message, "details": details or []},
        "meta": build_meta(request, model_version),
    }
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def paginate(items: list[Any], total: int, page: int, page_size: int) -> dict[str, Any]:
    return {
        "items": items,
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": math.ceil(total / page_size) if total else 0,
    }


class ApiError(Exception):
    """Raise from anywhere in a request; rendered as an envelope error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: list[dict[str, Any]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []
        self.headers = headers
