"""Review queue, physician confirmation/override, and audit-log endpoints.

Paths are PROPOSED (the brief leaves them unspecified); written lead approval is
required before contract freeze.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import get_db, get_ml, pagination, parse_sort, require
from app.api.envelope import ApiError, ok, paginate
from app.api.schemas import ConfirmRequest, OverrideRequest
from app.audit.log import row_to_dict
from app.ml_gateway import MLGateway
from app.review import service
from app.security.jwt_auth import Principal
from app.security.rbac import Permission as P

router = APIRouter()

_QUEUE_SORT = {"created_at": "q.created_at", "id": "q.id", "confidence": "c.top_1_confidence"}


@router.get("/review-queue", summary="List AE codes awaiting (or past) physician review")
def list_queue(
    request: Request,
    status: Optional[str] = Query("OPEN", pattern="^(OPEN|CONFIRMED|OVERRIDDEN|ALL)$"),
    reason: Optional[str] = Query(None, pattern="^(REVIEW_REQUIRED|AMBIGUOUS|CONFLICT)$"),
    usubjid: Optional[str] = Query(None),
    sort: Optional[str] = Query(None, description="id | created_at | confidence; prefix '-' for desc"),
    page_params: tuple[int, int] = Depends(pagination),
    _: Principal = Depends(require(P.REVIEW_READ)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    page, page_size = page_params
    where, args = ["1=1"], []
    if status != "ALL":
        where.append("q.status = ?"); args.append(status)
    if reason:
        where.append("q.reason = ?"); args.append(reason)
    if usubjid:
        where.append("q.usubjid = ?"); args.append(usubjid)
    w = " AND ".join(where)
    order = parse_sort(sort, _QUEUE_SORT, "id")
    total = conn.execute(
        f"SELECT COUNT(*) FROM review_queue q JOIN ae_coding c ON c.id=q.ae_coding_id WHERE {w}", args
    ).fetchone()[0]
    rows = conn.execute(f"{service.ITEM_SQL} WHERE {w} ORDER BY {order}, q.id LIMIT ? OFFSET ?",
                        [*args, page_size, (page - 1) * page_size]).fetchall()
    return ok(request, paginate([service.item_to_dict(r, ml) for r in rows], total, page, page_size))


@router.get("/review-queue/{item_id}", summary="One review queue item with model candidates")
def get_queue_item(
    item_id: int,
    request: Request,
    _: Principal = Depends(require(P.REVIEW_READ)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    row = service.get_item(conn, item_id)
    if row is None:
        raise ApiError(404, "REVIEW_ITEM_NOT_FOUND", "Review queue item not found.")
    return ok(request, service.item_to_dict(row, ml))


@router.post("/review-queue/{item_id}/confirm", summary="Physician confirms the model's top-1 term")
def confirm_item(
    item_id: int,
    body: ConfirmRequest,
    request: Request,
    principal: Principal = Depends(require(P.REVIEW_DECIDE)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    data = service.decide(conn, ml, item_id=item_id, principal=principal, request_id=request.state.request_id,
                          decision="CONFIRMED", term_id=None, reason=body.reason,
                          window_days=request.app.state.settings.reconciliation_window_days)
    return ok(request, data)


@router.post("/review-queue/{item_id}/override", summary="Physician overrides with a different term + reason")
def override_item(
    item_id: int,
    body: OverrideRequest,
    request: Request,
    principal: Principal = Depends(require(P.REVIEW_DECIDE)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    data = service.decide(conn, ml, item_id=item_id, principal=principal, request_id=request.state.request_id,
                          decision="OVERRIDDEN", term_id=body.term_id, reason=body.reason,
                          window_days=request.app.state.settings.reconciliation_window_days)
    return ok(request, data)


_AUDIT_SORT = {"id": "id", "ts_utc": "ts_utc"}


@router.get("/audit-log", summary="Append-only audit trail (read-only)")
def audit_log(
    request: Request,
    action: Optional[str] = Query(None),
    entity_type: Optional[str] = Query(None),
    entity_id: Optional[str] = Query(None),
    sort: Optional[str] = Query(None, description="id | ts_utc; prefix '-' for desc"),
    page_params: tuple[int, int] = Depends(pagination),
    _: Principal = Depends(require(P.AUDIT_READ)),
    conn: sqlite3.Connection = Depends(get_db),
):
    page, page_size = page_params
    where, args = ["1=1"], []
    for col, val in (("action", action), ("entity_type", entity_type), ("entity_id", entity_id)):
        if val is not None:
            where.append(f"{col} = ?"); args.append(val)
    w = " AND ".join(where)
    total = conn.execute(f"SELECT COUNT(*) FROM audit_log WHERE {w}", args).fetchone()[0]
    rows = conn.execute(f"SELECT * FROM audit_log WHERE {w} ORDER BY {parse_sort(sort, _AUDIT_SORT, '-id')} "
                        "LIMIT ? OFFSET ?", [*args, page_size, (page - 1) * page_size]).fetchall()
    return ok(request, paginate([row_to_dict(r) for r in rows], total, page, page_size))
