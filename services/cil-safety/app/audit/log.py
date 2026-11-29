"""Append-only audit trail.

Each record: actor, action, timestamp (UTC), old value, new value, reason, plus the
request id and entity. The table rejects UPDATE/DELETE at the database level
(see schema triggers). Values hold codes and statuses, not clinical free text.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional


def record(
    conn: sqlite3.Connection,
    *,
    request_id: str,
    actor: str,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str,
    old_value: Optional[dict[str, Any]] = None,
    new_value: Optional[dict[str, Any]] = None,
    reason: Optional[str] = None,
) -> int:
    cur = conn.execute(
        """INSERT INTO audit_log (ts_utc, request_id, actor, actor_role, action, entity_type, entity_id,
                                  old_value, new_value, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            request_id,
            actor,
            actor_role,
            action,
            entity_type,
            entity_id,
            json.dumps(old_value, sort_keys=True) if old_value is not None else None,
            json.dumps(new_value, sort_keys=True) if new_value is not None else None,
            reason,
        ),
    )
    return int(cur.lastrowid)


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in ("old_value", "new_value"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d
