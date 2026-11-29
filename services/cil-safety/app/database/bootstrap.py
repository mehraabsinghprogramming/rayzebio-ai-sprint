"""Create the schema and load the study once. Shared by app startup and scripts/seed.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from app.audit import log as audit
from app.config import Settings
from app.database.connection import init_db, transaction
from app.database.loader import is_loaded, load_study
from app.ml_gateway import MLGateway


def reset_database_file(database_path: str) -> None:
    """Delete the SQLite file (and WAL/SHM side files). Used only by the seed script."""
    for suffix in ("", "-wal", "-shm"):
        Path(database_path + suffix).unlink(missing_ok=True)


def bootstrap(settings: Settings, ml: MLGateway, actor: str = "system") -> Optional[dict[str, Any]]:
    """Initialise schema; load study data if the DB is empty. Returns the load summary or None."""
    init_db(settings.database_path)
    with transaction(settings.database_path) as conn:
        if is_loaded(conn):
            return None
        summary = load_study(conn, ml, settings.data_dir, settings.fixtures_dir,
                             settings.reconciliation_window_days)
        audit.record(conn, request_id="startup", actor=actor, actor_role="SYSTEM",
                     action="DATA_LOADED", entity_type="study", entity_id="RZ-SIM-001",
                     new_value={k: v for k, v in summary.items() if k != "changes"})
        return summary
