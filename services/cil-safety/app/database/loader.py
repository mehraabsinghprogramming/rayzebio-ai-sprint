"""Load SDTM-style CSVs into SQLite and derive coding, grading, reconciliation and flags.

Inputs are the runtime CSVs only (dm/ex/ae/lb). Ground-truth metadata is never read.
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.ml_gateway import MLGateway
from app.reconciliation import engine
from app.reconciliation.dates import parse_date_range

logger = logging.getLogger("cil_safety.loader")

DOMAINS = ("dm", "ex", "ae", "lb")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v: Any) -> Optional[float]:
    try:
        return float(v) if v not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> Optional[int]:
    f = _f(v)
    return int(f) if f is not None else None


def resolve_data_dir(data_dir: str, fixtures_dir: str) -> tuple[Optional[Path], str]:
    """Prefer full synthetic data; fall back to tracked 8-row fixtures."""
    full = Path(data_dir)
    if all((full / f"{d}.csv").exists() for d in DOMAINS):
        return full, "synthetic"
    fx = Path(fixtures_dir)
    if all((fx / f"sample_{d}.csv").exists() for d in DOMAINS):
        return fx, "fixtures"
    return None, "none"


def is_loaded(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT COUNT(*) FROM subjects").fetchone()[0] > 0


def load_study(conn: sqlite3.Connection, ml: MLGateway, data_dir: str, fixtures_dir: str,
               window_days: int = 7) -> dict[str, Any]:
    src, kind = resolve_data_dir(data_dir, fixtures_dir)
    if src is None:
        logger.warning("no study data found; service starts empty", extra={"event": "load_skipped"})
        return {"source": "none"}

    def path(d: str) -> Path:
        return src / (f"{d}.csv" if kind == "synthetic" else f"sample_{d}.csv")

    dm, ex, ae, lb = (_read_csv(path(d)) for d in DOMAINS)

    conn.executemany(
        "INSERT OR REPLACE INTO subjects VALUES (?,?,?,?,?,?,?,?)",
        [(r["USUBJID"], r["STUDYID"], r["SITEID"], r.get("COUNTRY"), _i(r.get("AGE")),
          r.get("SEX"), r["ARM"], r.get("RFSTDTC")) for r in dm],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO exposures VALUES (?,?,?,?,?,?,?)",
        [(str(r["EXSEQ"]), r["USUBJID"], r.get("EXTRT"), _f(r.get("EXDOSE")), r.get("EXDOSU"),
          r["EXSTDTC"], _i(r.get("EXCYCL"))) for r in ex],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO adverse_events VALUES (?,?,?,?,?,?,?,?)",
        [(str(r["AESEQ"]), r["USUBJID"], r["AEVERBATIM"], r.get("AESTDTC"), r.get("AEENDTC") or "",
          _i(r.get("AETOXGR")), r.get("AESER"), r.get("AEOUT")) for r in ae],
    )

    # AE coding via the ML package (one vectorised batch).
    results = ml.code_ae_records(
        [{"verbatim": r["AEVERBATIM"], "ae_seq": str(r["AESEQ"]), "usubjid": r["USUBJID"],
          "study_id": r.get("STUDYID") or "RZ-SIM-001"} for r in ae]
    )
    now = utcnow()
    for res in results:
        upsert_coding(conn, res.model_dump(mode="json"), request_id="startup-load", now=now)

    # Lab normalisation + grading via the ML package.
    lab_recs = ml.prepare_lab_records(lb)
    raw_by_seq = {str(r["LBSEQ"]): r for r in lb}
    conn.executemany(
        "INSERT OR REPLACE INTO lab_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                rec.lb_seq, rec.usubjid, str(rec.analyte.value if hasattr(rec.analyte, "value") else rec.analyte),
                _f(raw_by_seq[rec.lb_seq].get("LBRESN")), raw_by_seq[rec.lb_seq].get("LBUNIT"),
                _f(raw_by_seq[rec.lb_seq].get("LBSTNRLO")), _f(raw_by_seq[rec.lb_seq].get("LBSTNRHI")),
                rec.lbdtc, int(rec.is_partial_date), rec.value_norm, rec.unit_norm, rec.lln_norm,
                int(rec.grade), rec.grade_label, rec.grading_status.value, rec.matching_term_id,
                int(rec.eligible_for_reconciliation), int(rec.is_unresolved), rec.unresolved_reason,
                rec.rule_version,
            )
            for rec in lab_recs
        ],
    )

    stats = refresh_derived(conn, ml, window_days)
    summary = {"source": kind, "dm": len(dm), "ex": len(ex), "ae": len(ae), "lb": len(lb), **stats}
    logger.info("study data loaded", extra={"event": "load_complete", "rows": summary})
    return summary


def upsert_coding(conn: sqlite3.Connection, res: dict[str, Any], request_id: str, now: str) -> tuple[int, bool]:
    """Insert or refresh a model coding result.

    Returns (ae_coding_id, persisted). A row that a physician already confirmed or
    overrode is never overwritten by a later model run.
    """
    existing = conn.execute(
        "SELECT id, final_status FROM ae_coding WHERE usubjid=? AND ae_seq=?",
        (res["usubjid"], res["ae_seq"]),
    ).fetchone()
    if existing and existing["final_status"] in ("CONFIRMED", "OVERRIDDEN"):
        return existing["id"], False

    auto = res["review_status"] == "AUTO_CODED"
    final_status = "AUTO_CODED" if auto else "PENDING_REVIEW"
    final_term = res["top_1_term_id"] if auto else None
    values = (
        request_id, res["model_version"], res["top_1_term_id"], float(res["top_1_confidence"]),
        res["review_status"], res.get("review_reason"), int(bool(res.get("is_ambiguous"))),
        json.dumps(res.get("top_candidates", [])), final_term, final_status, now,
    )
    if existing:
        conn.execute(
            """UPDATE ae_coding SET request_id=?, model_version=?, top_1_term_id=?, top_1_confidence=?,
               review_status=?, review_reason=?, is_ambiguous=?, candidates_json=?, final_term_id=?,
               final_status=?, coded_at=? WHERE id=?""",
            (*values, existing["id"]),
        )
        coding_id = existing["id"]
    else:
        cur = conn.execute(
            """INSERT INTO ae_coding (request_id, model_version, top_1_term_id, top_1_confidence,
               review_status, review_reason, is_ambiguous, candidates_json, final_term_id, final_status,
               coded_at, usubjid, ae_seq) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (*values, res["usubjid"], res["ae_seq"]),
        )
        coding_id = cur.lastrowid

    if not auto:
        conn.execute(
            """INSERT INTO review_queue (ae_coding_id, usubjid, ae_seq, reason, status, created_at)
               VALUES (?,?,?,?, 'OPEN', ?)
               ON CONFLICT(ae_coding_id) DO UPDATE SET reason=excluded.reason, status='OPEN',
               resolved_at=NULL, resolved_by=NULL""",
            (coding_id, res["usubjid"], res["ae_seq"], res["review_status"], now),
        )
    else:
        conn.execute("DELETE FROM review_queue WHERE ae_coding_id=? AND status='OPEN'", (coding_id,))
    return coding_id, True


def _ae_inputs(conn: sqlite3.Connection) -> list[engine.AEInput]:
    rows = conn.execute(
        """SELECT a.aeseq, a.usubjid, a.aestdtc, a.aeendtc, a.aeout, c.final_term_id, c.final_status,
                  c.candidates_json
           FROM adverse_events a LEFT JOIN ae_coding c ON c.usubjid=a.usubjid AND c.ae_seq=a.aeseq"""
    ).fetchall()
    out = []
    for r in rows:
        confirmed = r["final_status"] in ("AUTO_CODED", "CONFIRMED", "OVERRIDDEN")
        cands = tuple(c["term_id"] for c in json.loads(r["candidates_json"] or "[]"))
        out.append(engine.AEInput(
            ae_seq=r["aeseq"], usubjid=r["usubjid"], aestdtc=r["aestdtc"] or "", aeendtc=r["aeendtc"] or "",
            confirmed_term_id=r["final_term_id"] if confirmed else None,
            candidate_term_ids=() if confirmed else cands,
            is_confirmed=confirmed,
            is_ongoing=not (r["aeendtc"] or "").strip(),
        ))
    return out


def _lab_inputs(conn: sqlite3.Connection) -> list[engine.LabInput]:
    return [
        engine.LabInput(r["lbseq"], r["usubjid"], r["lbdtc"] or "", r["grade"], bool(r["eligible"]),
                        bool(r["is_unresolved"]), r["matching_term_id"])
        for r in conn.execute("SELECT * FROM lab_results")
    ]


def refresh_derived(
    conn: sqlite3.Connection,
    ml: MLGateway,
    window_days: int = 7,
    audit_ctx: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Recompute reconciliation and data-quality flags from current persisted state.

    When `audit_ctx` (request_id, actor, actor_role, reason) is given, every lab whose
    reconciliation status changed gets an append-only audit entry (old -> new status).
    """
    from app.audit import log as audit  # local import avoids a cycle at module load

    now = utcnow()
    before = {r[0]: r[1] for r in conn.execute("SELECT lbseq, status FROM reconciliation_results")}
    results = engine.reconcile(_lab_inputs(conn), _ae_inputs(conn), window_days)
    # Empty `before` means first load (audited once as DATA_LOADED), not a change.
    changes = [
        {"lb_seq": r.lb_seq, "usubjid": r.usubjid, "from": before.get(r.lb_seq), "to": r.status}
        for r in results
        if before and r.status != engine.NOT_ELIGIBLE and before.get(r.lb_seq) != r.status
    ]
    if audit_ctx:
        for ch in changes:
            audit.record(
                conn, request_id=audit_ctx["request_id"], actor=audit_ctx["actor"],
                actor_role=audit_ctx["actor_role"], action="RECONCILIATION_STATUS_CHANGED",
                entity_type="reconciliation_result", entity_id=ch["lb_seq"],
                old_value={"status": ch["from"]}, new_value={"status": ch["to"]},
                reason=audit_ctx.get("reason"),
            )
    conn.execute("DELETE FROM reconciliation_results")
    conn.executemany(
        "INSERT INTO reconciliation_results VALUES (?,?,?,?,?,?,?,?,?)",
        [(r.lb_seq, r.usubjid, r.status, None if r.is_gap is None else int(r.is_gap), r.target_term_id,
          json.dumps(list(r.matched_ae_seqs)), int(r.requires_human_review), r.rationale, now)
         for r in results if r.status != engine.NOT_ELIGIBLE],
    )
    n_flags = rebuild_flags(conn, ml, now)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return {"reconciliation": counts, "flags": n_flags, "changes": changes}


_RECON_FLAG = {
    engine.UNRECONCILED_GAP: ("RECONCILIATION_GAP", "HIGH"),
    engine.INDETERMINATE_PARTIAL_DATE: ("RECONCILIATION_INDETERMINATE", "MEDIUM"),
    engine.PENDING_AE_CONFIRMATION: ("RECONCILIATION_PENDING_AE_CODE", "MEDIUM"),
}


def rebuild_flags(conn: sqlite3.Connection, ml: MLGateway, now: str) -> int:
    site = {r["usubjid"]: r["siteid"] for r in conn.execute("SELECT usubjid, siteid FROM subjects")}
    flags: list[tuple] = []

    def add(ftype, sev, usubjid, etype, eid, msg):
        flags.append((f"{ftype}:{etype}:{eid}", ftype, sev, usubjid, site.get(usubjid), etype, eid, msg, now))

    for r in conn.execute(
        """SELECT rr.*, l.lbtest, l.grade FROM reconciliation_results rr
           JOIN lab_results l ON l.lbseq = rr.lbseq"""
    ):
        if r["status"] in _RECON_FLAG:
            ftype, sev = _RECON_FLAG[r["status"]]
            term = ml.term(r["target_term_id"])
            add(ftype, sev, r["usubjid"], "LB", r["lbseq"],
                f"Grade {r['grade']} {r['lbtest'].lower()}: expected AE "
                f"'{term.preferred_term if term else r['target_term_id']}'. {r['rationale']}")

    for r in conn.execute("SELECT * FROM lab_results WHERE is_unresolved=1 AND grade != -2"):
        add("LAB_UNGRADABLE", "MEDIUM", r["usubjid"], "LB", r["lbseq"],
            f"{r['lbtest'].lower()} could not be graded: {r['unresolved_reason'] or 'unresolved'}.")
    for r in conn.execute("SELECT lbseq, usubjid, lbdtc FROM lab_results WHERE is_partial_date=1"):
        add("PARTIAL_DATE", "LOW", r["usubjid"], "LB", r["lbseq"],
            f"Lab collection date is partial ({r['lbdtc']}); day not imputed.")

    for r in conn.execute("SELECT aeseq, usubjid, aestdtc, aeendtc FROM adverse_events"):
        start, end = parse_date_range(r["aestdtc"]), parse_date_range(r["aeendtc"])
        if start is None:
            add("AE_START_DATE_MISSING", "MEDIUM", r["usubjid"], "AE", r["aeseq"], "AE start date missing or invalid.")
        elif start.is_partial:
            add("PARTIAL_DATE", "LOW", r["usubjid"], "AE", r["aeseq"], f"AE start date is partial ({r['aestdtc']}).")
        if end is not None and end.is_partial:
            add("PARTIAL_DATE", "LOW", r["usubjid"], "AE", f"{r['aeseq']}-end",
                f"AE end date is partial ({r['aeendtc']}).")
        if start and end and end.latest < start.earliest:
            add("AE_END_BEFORE_START", "MEDIUM", r["usubjid"], "AE", r["aeseq"], "AE end date precedes start date.")

    for r in conn.execute(
        "SELECT q.ae_seq, q.usubjid, q.reason FROM review_queue q WHERE q.status='OPEN'"
    ):
        add("AE_CODE_REVIEW_REQUIRED", "MEDIUM", r["usubjid"], "AE", r["ae_seq"],
            f"AE coding needs physician review ({r['reason']}).")

    for table, key in (("adverse_events", "aeseq"), ("lab_results", "lbseq"), ("exposures", "exseq")):
        for r in conn.execute(
            f"SELECT t.{key} AS k, t.usubjid FROM {table} t LEFT JOIN subjects s ON s.usubjid=t.usubjid "
            "WHERE s.usubjid IS NULL"
        ):
            add("ORPHAN_RECORD", "HIGH", r["usubjid"], table.upper(), r["k"], "Record has no matching DM subject.")

    conn.execute("DELETE FROM data_quality_flags")
    conn.executemany("INSERT OR REPLACE INTO data_quality_flags VALUES (?,?,?,?,?,?,?,?,?)", flags)
    return len(flags)
