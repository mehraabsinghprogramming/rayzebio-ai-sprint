"""JWT validation (HS256, development secret from env / .env.example).

Required claims: `sub` (user id), `role` (one of the four official roles), `exp`.
Optional: `iss` (checked only when JWT_ISSUER is configured).
Missing/invalid/expired token -> 401. Valid token, wrong role -> 403 (see deps).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

from app.api.envelope import ApiError
from app.config import Settings
from app.security.rbac import Role

_WWW = {"WWW-Authenticate": "Bearer"}


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: Role


def _unauthorized(message: str) -> ApiError:
    return ApiError(401, "UNAUTHORIZED", message, headers=_WWW)


def decode_token(authorization: str | None, settings: Settings) -> Principal:
    if not authorization:
        raise _unauthorized("Missing bearer token.")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise _unauthorized("Authorization header must be 'Bearer <token>'.")
    try:
        claims = jwt.decode(
            token.strip(),
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "sub", "role"], "verify_iss": settings.jwt_issuer is not None},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Token has expired.") from None
    except jwt.PyJWTError:
        raise _unauthorized("Token is invalid.") from None

    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise _unauthorized("Token subject is invalid.")
    try:
        role = Role(claims.get("role"))
    except ValueError:
        # Authenticated but holds no recognised role: treat as forbidden, not unauthenticated.
        raise ApiError(403, "FORBIDDEN", "Token role is not permitted for this service.") from None
    return Principal(user_id=sub, role=role)


def issue_token(settings: Settings, user_id: str, role: Role | str, ttl_minutes: int = 60) -> str:
    """Development helper (scripts/make_dev_token.py, tests). Not exposed over HTTP."""
    now = datetime.now(timezone.utc)
    claims = {
        "sub": user_id,
        "role": role.value if isinstance(role, Role) else role,
        "iat": now,
        "exp": now + timedelta(minutes=ttl_minutes),
    }
    if settings.jwt_issuer:
        claims["iss"] = settings.jwt_issuer
    return jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)
