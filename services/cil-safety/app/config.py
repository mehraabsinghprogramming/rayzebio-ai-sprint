"""Service settings, read once from environment variables.

Every value has a development default so `uvicorn app.main:app` works locally.
The JWT secret default is a DEVELOPMENT-ONLY value documented in `.env.example`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]  # services/cil-safety
REPO_ROOT = SERVICE_ROOT.parents[1]

API_PREFIX = "/api/v1/ai/cil-safety"
SERVICE_VERSION = "CIL-SVC-v0.1.1"
CONTRACT_VERSION = "0.1.1"

DEV_JWT_SECRET = "dev-only-cil-safety-secret-change-me-0123456789"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    jwt_secret: str = DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_issuer: str | None = None
    database_path: str = str(SERVICE_ROOT / "var" / "cil_safety.db")
    data_dir: str = str(REPO_ROOT / "data" / "synthetic")
    fixtures_dir: str = str(REPO_ROOT / "data" / "fixtures")
    load_data_on_startup: bool = True
    reconciliation_window_days: int = 7
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = field(default_factory=tuple)


def load_settings() -> Settings:
    defaults = Settings()
    return Settings(
        jwt_secret=os.getenv("JWT_SECRET", defaults.jwt_secret),
        jwt_algorithm=os.getenv("JWT_ALGORITHM", defaults.jwt_algorithm),
        jwt_issuer=os.getenv("JWT_ISSUER") or None,
        database_path=os.getenv("DATABASE_PATH", defaults.database_path),
        data_dir=os.getenv("DATA_DIR", defaults.data_dir),
        fixtures_dir=os.getenv("FIXTURES_DIR", defaults.fixtures_dir),
        load_data_on_startup=_env_bool("LOAD_DATA_ON_STARTUP", defaults.load_data_on_startup),
        reconciliation_window_days=int(
            os.getenv("RECONCILIATION_WINDOW_DAYS", defaults.reconciliation_window_days)
        ),
        log_level=os.getenv("LOG_LEVEL", defaults.log_level).upper(),
    )
