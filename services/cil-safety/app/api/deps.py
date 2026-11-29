"""FastAPI dependencies: settings, DB connection, ML gateway, authentication, RBAC."""

from __future__ import annotations

import sqlite3
from typing import Iterator

from fastapi import Depends, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api.envelope import ApiError
from app.config import Settings
from app.database.connection import connect
from app.ml_gateway import MLGateway
from app.security.jwt_auth import Principal, decode_token
from app.security.rbac import Permission, has_permission


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_ml(request: Request) -> MLGateway:
    return request.app.state.ml


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    conn = connect(request.app.state.settings.database_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Declares the bearer scheme in OpenAPI so Swagger UI shows the "Authorize" button.
# auto_error=False: our own decode_token produces the enveloped 401 responses.
bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerJWT",
    description="HS256 JWT with claims sub, role, exp. Mint one with scripts/make_dev_token.py.",
)


def get_principal(
    request: Request,
    settings: Settings = Depends(get_settings),
    _credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> Principal:
    principal = decode_token(request.headers.get("authorization"), settings)
    request.state.role = principal.role.value  # role (not user id) appears in access logs
    return principal


def require(*any_of: Permission):
    """Allow the request if the caller's role holds at least one of the permissions."""

    def checker(principal: Principal = Depends(get_principal)) -> Principal:
        if not any(has_permission(principal.role, p) for p in any_of):
            raise ApiError(403, "FORBIDDEN", f"Role {principal.role.value} is not permitted to perform this action.")
        return principal

    return checker


def pagination(page: int = 1, page_size: int = 25) -> tuple[int, int]:
    from app.api.envelope import MAX_PAGE_SIZE

    if page < 1:
        raise ApiError(422, "VALIDATION_ERROR", "page must be >= 1.", [{"field": "page"}])
    if page_size < 1 or page_size > MAX_PAGE_SIZE:
        raise ApiError(422, "VALIDATION_ERROR", f"page_size must be between 1 and {MAX_PAGE_SIZE}.",
                       [{"field": "page_size"}])
    return page, page_size


def parse_sort(sort: str | None, allowed: dict[str, str], default: str) -> str:
    """`sort=field` ascending or `sort=-field` descending; maps to whitelisted SQL columns."""
    raw = (sort or default).strip()
    desc = raw.startswith("-")
    key = raw.lstrip("-+")
    if key not in allowed:
        raise ApiError(422, "VALIDATION_ERROR", f"sort must be one of: {', '.join(sorted(allowed))} (prefix '-' for descending).",
                       [{"field": "sort"}])
    return f"{allowed[key]} {'DESC' if desc else 'ASC'}"
