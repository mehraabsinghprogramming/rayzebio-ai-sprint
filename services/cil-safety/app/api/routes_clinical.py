"""Timeline, AE-by-grade summary and data-quality flag endpoints."""

from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import get_db, get_ml, pagination, parse_sort, require
from app.api.envelope import ApiError, ok, paginate
from app.ml_gateway import MLGateway
from app.security.jwt_auth import Principal
from app.security.rbac import Permission as P
from app.security.rbac import has_permission
from app.timeline.builder import build_timeline

router = APIRouter()

GRADES = (1, 2, 3, 4)


@router.get("/subjects/{usubjid}/timeline", summary="Subject safety timeline (doses, AEs, lab grades)")
def subject_timeline(
    usubjid: str,
    request: Request,
    _: Principal = Depends(require(P.TIMELINE_READ)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    data = build_timeline(conn, ml, usubjid)
    if data is None:
        raise ApiError(404, "SUBJECT_NOT_FOUND", "No subject with that USUBJID.")
    return ok(request, data)


def _check_choice(conn: sqlite3.Connection, column: str, value: Optional[str], field: str) -> Optional[str]:
    if value is None:
        return None
    known = {r[0] for r in conn.execute(f"SELECT DISTINCT {column} FROM subjects")}
    match = next((k for k in known if k.lower() == value.strip().lower()), None)
    if match is None:
        raise ApiError(422, "VALIDATION_ERROR", f"Unknown {field}. Allowed: {', '.join(sorted(known))}.",
                       [{"field": field}])
    return match


@router.get("/summary/ae-by-grade", summary="AE counts by preferred term and grade (filters: arm, site, term)")
def ae_by_grade(
    request: Request,
    arm: Optional[str] = Query(None, description="Exact arm name (case-insensitive)"),
    site: Optional[str] = Query(None, description="Site id, e.g. SITE01"),
    term: Optional[str] = Query(None, description="Term id (CIL-...) or preferred term"),
    sort: Optional[str] = Query(None, description="total | term_id | preferred_term | site; prefix '-' for desc"),
    page_params: tuple[int, int] = Depends(pagination),
    principal: Principal = Depends(require(P.SUMMARY_FULL, P.SUMMARY_SITE_COUNTS)),
    ml: MLGateway = Depends(get_ml),
    conn: sqlite3.Connection = Depends(get_db),
):
    page, page_size = page_params
    arm_v = _check_choice(conn, "arm", arm, "arm")
    site_v = _check_choice(conn, "siteid", site, "site")
    full_view = has_permission(principal.role, P.SUMMARY_FULL)

    where, args = ["1=1"], []
    if arm_v:
        where.append("s.arm = ?"); args.append(arm_v)
    if site_v:
        where.append("s.siteid = ?"); args.append(site_v)

    if not full_view:
        # CLINOPS: site-level counts only, aggregated in SQL; term detail never queried.
        if term is not None:
            raise ApiError(403, "FORBIDDEN", "Term-level filtering is not permitted for this role.")
        rows = conn.execute(
            f"""SELECT s.siteid AS site, a.aetoxgr AS grade, COUNT(*) AS n, COUNT(DISTINCT a.usubjid) AS subj
                FROM adverse_events a JOIN subjects s ON s.usubjid = a.usubjid
                WHERE {' AND '.join(where)} GROUP BY s.siteid, a.aetoxgr""", args).fetchall()
        subj_rows = conn.execute(
            f"""SELECT s.siteid AS site, COUNT(DISTINCT a.usubjid) AS subj
                FROM adverse_events a JOIN subjects s ON s.usubjid = a.usubjid
                WHERE {' AND '.join(where)} GROUP BY s.siteid""", args).fetchall()
        subj_by_site = {r["site"]: r["subj"] for r in subj_rows}
        table: dict[str, dict] = {}
        for r in rows:
            t = table.setdefault(r["site"], {"site": r["site"], **{f"grade_{g}": 0 for g in GRADES}, "total": 0})
            if r["grade"] in GRADES:
                t[f"grade_{r['grade']}"] += r["n"]
            t["total"] += r["n"]
        for site_id, t in table.items():
            t["subjects_with_ae"] = subj_by_site.get(site_id, 0)
        items = list(table.values())
        sort_key = parse_sort(sort, {"site": "site", "total": "total"}, "site")
        view = "site_counts"
    else:
        term_ids: Optional[list[str]] = None
        if term is not None:
            matches = ml.find_terms(term)
            if not matches:
                raise ApiError(422, "UNKNOWN_TERM", "term does not match any dictionary term id or preferred term.",
                               [{"field": "term"}])
            term_ids = [m.term_id for m in matches]
            where.append(f"c.final_term_id IN ({','.join('?' * len(term_ids))})"); args.extend(term_ids)
        rows = conn.execute(
            f"""SELECT c.final_term_id AS term_id, a.aetoxgr AS grade, a.usubjid
                FROM adverse_events a JOIN subjects s ON s.usubjid = a.usubjid
                LEFT JOIN ae_coding c ON c.usubjid = a.usubjid AND c.ae_seq = a.aeseq
                WHERE {' AND '.join(where)}""", args).fetchall()
        table, subjects = {}, {}
        for r in rows:
            key = r["term_id"] or "__PENDING__"
            if key not in table:
                info = ml.term(r["term_id"])
                table[key] = {
                    "term_id": r["term_id"],
                    "preferred_term": info.preferred_term if info else "Pending coding review",
                    "soc": info.soc if info else None,
                    **{f"grade_{g}": 0 for g in GRADES}, "total": 0,
                }
                subjects[key] = set()
            t = table[key]
            if r["grade"] in GRADES:
                t[f"grade_{r['grade']}"] += 1
            t["total"] += 1
            subjects[key].add(r["usubjid"])
        for key, t in table.items():
            t["subjects_with_ae"] = len(subjects[key])
        items = list(table.values())
        sort_key = parse_sort(sort, {"total": "total", "term_id": "term_id", "preferred_term": "preferred_term"},
                              "-total")
        view = "full"

    field, direction = sort_key.split()
    items.sort(key=lambda x: (x[field] is None, x[field] if x[field] is not None else ""),
               reverse=direction == "DESC")
    totals = {f"grade_{g}": sum(i[f"grade_{g}"] for i in items) for g in GRADES}
    totals["total"] = sum(i["total"] for i in items)
    start = (page - 1) * page_size
    return ok(request, {
        "view": view,
        "filters": {"arm": arm_v, "site": site_v, "term": term if full_view else None},
        "grade_source": "investigator-reported AETOXGR",
        "totals": totals,
        **paginate(items[start:start + page_size], len(items), page, page_size),
    })


_FLAG_SORT = {
    "severity": "CASE severity WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END",
    "flag_type": "flag_type",
    "usubjid": "usubjid",
    "site": "siteid",
}


@router.get("/data-quality/flags", summary="Paginated data-quality flags (incl. potential missing AEs)")
def data_quality_flags(
    request: Request,
    flag_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None, pattern="^(HIGH|MEDIUM|LOW)$"),
    site: Optional[str] = Query(None),
    usubjid: Optional[str] = Query(None),
    sort: Optional[str] = Query(None, description="severity | flag_type | usubjid | site; prefix '-' for desc"),
    page_params: tuple[int, int] = Depends(pagination),
    _: Principal = Depends(require(P.FLAGS_READ)),
    conn: sqlite3.Connection = Depends(get_db),
):
    page, page_size = page_params
    where, args = ["1=1"], []
    for col, val in (("flag_type", flag_type), ("severity", severity), ("siteid", site), ("usubjid", usubjid)):
        if val is not None:
            where.append(f"{col} = ?"); args.append(val)
    order = parse_sort(sort, _FLAG_SORT, "severity")
    w = " AND ".join(where)
    total = conn.execute(f"SELECT COUNT(*) FROM data_quality_flags WHERE {w}", args).fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM data_quality_flags WHERE {w} ORDER BY {order}, flag_id LIMIT ? OFFSET ?",
        [*args, page_size, (page - 1) * page_size]).fetchall()
    by_type = {r[0]: r[1] for r in conn.execute(
        f"SELECT flag_type, COUNT(*) FROM data_quality_flags WHERE {w} GROUP BY flag_type", args)}
    items = [{**dict(r), "site": r["siteid"]} for r in rows]
    for i in items:
        i.pop("siteid")
    return ok(request, {"counts_by_type": by_type, **paginate(items, total, page, page_size)})
