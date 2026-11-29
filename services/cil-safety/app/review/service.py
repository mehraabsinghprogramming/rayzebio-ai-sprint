"""Human review queue and physician confirm/override workflow.

Low-confidence, ambiguous or conflicting AE codes are never auto-accepted. They wait
here until a SAFETY_PHYSICIAN confirms the model's top candidate or overrides it with
a dictionary term and a reason. Each decision updates the effective code, writes an
append-only audit record (old -> new) and re-runs reconciliation, because a confirmed
code can close (or open) a potential missing-AE gap.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from app.api.envelope import ApiError
from app.audit import log as audit
from app.database.loader import refresh_derived
from app.ml_gateway import MLGateway
from app.security.jwt_auth import Principal

ITEM_SQL = """
SELECT q.id, q.usubjid, q.ae_seq, q.reason, q.status, q.created_at, q.resolved_at, q.resolved_by,
       c.id AS coding_id, c.top_1_term_id, c.top_1_confidence, c.review_status, c.review_reason,
       c.is_ambiguous, c.candidates_json, c.final_term_id, c.final_status, c.model_version,
       a.verbatim, a.aetoxgr
FROM review_queue q
JOIN ae_coding c ON c.id = q.ae_coding_id
LEFT JOIN adverse_events a ON a.usubjid = q.usubjid AND a.aeseq = q.ae_seq
"""


def item_to_dict(row: sqlite3.Row, ml: MLGateway) -> dict[str, Any]:
    final = ml.term(row["final_term_id"])
    return {
        "id": row["id"],
        "usubjid": row["usubjid"],
        "ae_seq": row["ae_seq"],
        "verbatim": row["verbatim"],
        "investigator_grade": row["aetoxgr"],
        "queue_reason": row["reason"],
        "status": row["status"],
        "created_at": row["created_at"],
        "resolved_at": row["resolved_at"],
        "resolved_by": row["resolved_by"],
        "model": {
            "model_version": row["model_version"],
            "top_1_term_id": row["top_1_term_id"],
            "top_1_confidence": row["top_1_confidence"],
            "review_status": row["review_status"],
            "review_reason": row["review_reason"],
            "is_ambiguous": bool(row["is_ambiguous"]),
            "candidates": json.loads(row["candidates_json"] or "[]"),
        },
        "final_code": {
            "status": row["final_status"],
            "term_id": row["final_term_id"],
            "preferred_term": final.preferred_term if final else None,
            "soc": final.soc if final else None,
        },
    }


def get_item(conn: sqlite3.Connection, item_id: int) -> Optional[sqlite3.Row]:
    return conn.execute(ITEM_SQL + " WHERE q.id = ?", (item_id,)).fetchone()


def decide(
    conn: sqlite3.Connection,
    ml: MLGateway,
    *,
    item_id: int,
    principal: Principal,
    request_id: str,
    decision: str,  # "CONFIRMED" | "OVERRIDDEN"
    term_id: Optional[str],
    reason: Optional[str],
    window_days: int,
) -> dict[str, Any]:
    row = get_item(conn, item_id)
    if row is None:
        raise ApiError(404, "REVIEW_ITEM_NOT_FOUND", "Review queue item not found.")
    if row["status"] != "OPEN":
        raise ApiError(409, "REVIEW_ITEM_ALREADY_RESOLVED", f"Item is already {row['status']}.")

    if decision == "CONFIRMED":
        term_id = row["top_1_term_id"]
        if not term_id:
            raise ApiError(422, "CONFIRM_REQUIRES_TERM",
                           "Model has no single top candidate (ambiguous); use override with a term_id.")
    if ml.term(term_id) is None:
        raise ApiError(422, "UNKNOWN_TERM", "term_id is not in the clinical dictionary.", [{"field": "term_id"}])

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Guarded update: only one concurrent decision can win.
    cur = conn.execute(
        "UPDATE review_queue SET status=?, resolved_at=?, resolved_by=? WHERE id=? AND status='OPEN'",
        (decision, now, principal.user_id, item_id),
    )
    if cur.rowcount != 1:
        raise ApiError(409, "REVIEW_ITEM_ALREADY_RESOLVED", "Item was resolved by another request.")
    conn.execute(
        "UPDATE ae_coding SET final_term_id=?, final_status=?, decided_at=?, decided_by=? WHERE id=?",
        (term_id, decision, now, principal.user_id, row["coding_id"]),
    )
    audit.record(
        conn,
        request_id=request_id,
        actor=principal.user_id,
        actor_role=principal.role.value,
        action="AE_CODE_CONFIRMED" if decision == "CONFIRMED" else "AE_CODE_OVERRIDDEN",
        entity_type="ae_coding",
        entity_id=str(row["coding_id"]),
        old_value={"final_term_id": row["final_term_id"], "final_status": row["final_status"],
                   "model_top_1_term_id": row["top_1_term_id"], "model_review_status": row["review_status"]},
        new_value={"final_term_id": term_id, "final_status": decision},
        reason=reason,
    )
    before = {r[0]: r[1] for r in conn.execute(
        "SELECT lbseq, status FROM reconciliation_results WHERE usubjid=?", (row["usubjid"],))}
    refresh_derived(conn, ml, window_days)
    after = {r[0]: r[1] for r in conn.execute(
        "SELECT lbseq, status FROM reconciliation_results WHERE usubjid=?", (row["usubjid"],))}
    changed = [{"lb_seq": k, "from": before.get(k), "to": v} for k, v in after.items() if before.get(k) != v]

    return {"item": item_to_dict(get_item(conn, item_id), ml), "reconciliation_changes": changed}
