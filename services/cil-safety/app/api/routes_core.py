"""Health, AE coding and lab grading endpoints."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_db, get_ml, require
from app.api.envelope import ApiError, fail, ok
from app.api.schemas import AECodeBatchRequest, LabGradeBatchRequest
from app.audit import log as audit
from app.config import CONTRACT_VERSION, SERVICE_VERSION
from app.database.loader import refresh_derived, upsert_coding
from app.ml_gateway import MLGateway
from app.security.jwt_auth import Principal
from app.security.rbac import Permission as P

router = APIRouter()


@router.get("/health", summary="Service health (unauthenticated; access policy pending lead approval)")
def health(request: Request, ml: MLGateway = Depends(get_ml), conn: sqlite3.Connection = Depends(get_db)):
    try:
        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("subjects", "adverse_events", "lab_results", "review_queue")
        }
        db_ok = True
    except sqlite3.Error:
        counts, db_ok = {}, False
    ml_info = ml.health(request.state.request_id)
    healthy = db_ok and ml_info["ok"]
    return ok(request, {
        "status": "ok" if healthy else "degraded",
        "service_version": SERVICE_VERSION,
        "contract_version": CONTRACT_VERSION,
        "database": {"ok": db_ok, "row_counts": counts},
        "ml": ml_info,
    }, status_code=200 if healthy else 503)


@router.post("/ae/code", summary="Batch-code AE verbatims (top-3 candidates, confidence, review status)")
def code_aes(
    body: AECodeBatchRequest,
    request: Request,
    principal: Principal = Depends(require(P.AE_CODE)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    rid = request.state.request_id
    status, env = ml.code_ae_batch([i.model_dump() for i in body.items], rid)
    if status != 200:
        err = env.get("error") or {}
        return fail(request, status, err.get("code", "VALIDATION_ERROR"), err.get("message", "Invalid request."),
                    details=err.get("details"))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for res in env["data"]["results"]:
        prev = conn.execute(
            "SELECT final_term_id, final_status FROM ae_coding WHERE usubjid=? AND ae_seq=?",
            (res["usubjid"], res["ae_seq"]),
        ).fetchone()
        coding_id, persisted = upsert_coding(conn, res, request_id=rid, now=now)
        if persisted:
            audit.record(
                conn, request_id=rid, actor=principal.user_id, actor_role=principal.role.value,
                action="AE_CODED", entity_type="ae_coding", entity_id=str(coding_id),
                old_value=dict(prev) if prev else None,
                new_value={"top_1_term_id": res["top_1_term_id"], "review_status": res["review_status"],
                           "top_1_confidence": res["top_1_confidence"], "model_version": res["model_version"]},
            )
        queued = conn.execute(
            "SELECT id FROM review_queue WHERE ae_coding_id=? AND status='OPEN'", (coding_id,)
        ).fetchone()
        out.append({**res, "persisted": persisted, "review_queue_id": queued["id"] if queued else None,
                    "persistence_note": None if persisted else
                    "Existing physician decision kept; model output returned but not stored."})
    refresh_derived(conn, ml, request.app.state.settings.reconciliation_window_days, audit_ctx={
        "request_id": rid, "actor": principal.user_id, "actor_role": principal.role.value,
        "reason": "Recomputed after AE coding request"})
    return ok(request, {"count": len(out), "results": out}, model_version=ml.model_version)


@router.post("/labs/grade", summary="Batch-normalise and CTCAE-grade lab records (stateless)")
def grade_labs(
    body: LabGradeBatchRequest,
    request: Request,
    _: Principal = Depends(require(P.LAB_GRADE)),
    ml: MLGateway = Depends(get_ml),
):
    rid = request.state.request_id
    results = []
    for idx, item in enumerate(body.items):
        payload = {k: v for k, v in item.model_dump().items() if v is not None}
        status, env = ml.grade_lab(payload, rid)
        if status != 200:
            err = env.get("error") or {}
            raise ApiError(422, err.get("code", "VALIDATION_ERROR"),
                           f"Validation failed at items[{idx}]: {err.get('message', 'invalid lab record')}",
                           [{"index": idx, **d} for d in (err.get("details") or [])])
        results.append(env["data"])
    graded = sum(1 for r in results if r.get("grading_status") == "GRADED")
    return ok(request, {"count": len(results), "graded_count": graded, "results": results},
              model_version=ml.lab_rule_version)

