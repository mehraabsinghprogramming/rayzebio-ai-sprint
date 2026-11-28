"""Subject safety timeline: doses, AEs and graded labs ordered by date.

Study day is relative to the first dose (Day 1, no Day 0). Partial dates are kept
as-is: `study_day` is null and `study_day_range` gives the earliest/latest possible
day, so nothing is presented as more precise than the source.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from typing import Any, Optional

from app.ml_gateway import MLGateway
from app.reconciliation.dates import parse_date_range, study_day

_TYPE_ORDER = {"DOSE": 0, "AE": 1, "LAB": 2}


def _first_dose(conn: sqlite3.Connection, usubjid: str, rfstdtc: Optional[str]) -> Optional[date]:
    days = [parse_date_range(r["exstdtc"]) for r in
            conn.execute("SELECT exstdtc FROM exposures WHERE usubjid=?", (usubjid,))]
    full = [d.earliest for d in days if d and not d.is_partial]
    if full:
        return min(full)
    ref = parse_date_range(rfstdtc)
    return ref.earliest if ref and not ref.is_partial else None


def _timing(raw: Optional[str], first: Optional[date]) -> dict[str, Any]:
    rng = parse_date_range(raw)
    if rng is None:
        return {"date": raw or None, "date_precision": "unknown", "study_day": None, "study_day_range": None,
                "_sort": date.max}
    if first is None:
        return {"date": rng.raw, "date_precision": rng.precision, "study_day": None, "study_day_range": None,
                "_sort": rng.earliest}
    lo, hi = study_day(rng.earliest, first), study_day(rng.latest, first)
    return {
        "date": rng.raw,
        "date_precision": rng.precision,
        "study_day": lo if not rng.is_partial else None,
        "study_day_range": None if not rng.is_partial else [lo, hi],
        "_sort": rng.earliest,
    }


def build_timeline(conn: sqlite3.Connection, ml: MLGateway, usubjid: str) -> Optional[dict[str, Any]]:
    subj = conn.execute("SELECT * FROM subjects WHERE usubjid=?", (usubjid,)).fetchone()
    if subj is None:
        return None
    first = _first_dose(conn, usubjid, subj["rfstdtc"])
    events: list[dict[str, Any]] = []

    for r in conn.execute("SELECT * FROM exposures WHERE usubjid=?", (usubjid,)):
        events.append({"type": "DOSE", "id": r["exseq"], **_timing(r["exstdtc"], first),
                       "cycle": r["excycl"], "treatment": r["extrt"], "dose": r["exdose"],
                       "dose_unit": None if r["exdosu"] in (None, "", "N/A") else r["exdosu"]})

    for r in conn.execute(
        """SELECT a.*, c.final_term_id, c.final_status, c.top_1_term_id, c.top_1_confidence, c.review_status
           FROM adverse_events a LEFT JOIN ae_coding c ON c.usubjid=a.usubjid AND c.ae_seq=a.aeseq
           WHERE a.usubjid=?""", (usubjid,)
    ):
        term = ml.term(r["final_term_id"])
        end = parse_date_range(r["aeendtc"])
        events.append({
            "type": "AE", "id": r["aeseq"], **_timing(r["aestdtc"], first),
            "end_date": r["aeendtc"] or None,
            "end_date_precision": end.precision if end else None,
            "ongoing": not (r["aeendtc"] or "").strip(),
            "verbatim": r["verbatim"], "investigator_grade": r["aetoxgr"],
            "serious": r["aeser"] == "Y", "outcome": r["aeout"],
            "coding": {
                "status": r["final_status"],
                "term_id": r["final_term_id"],
                "preferred_term": term.preferred_term if term else None,
                "soc": term.soc if term else None,
                "model_top_1_term_id": r["top_1_term_id"],
                "model_confidence": r["top_1_confidence"],
            },
        })

    recon = {r["lbseq"]: r for r in conn.execute(
        "SELECT * FROM reconciliation_results WHERE usubjid=?", (usubjid,))}
    for r in conn.execute("SELECT * FROM lab_results WHERE usubjid=?", (usubjid,)):
        rr = recon.get(r["lbseq"])
        events.append({
            "type": "LAB", "id": r["lbseq"], **_timing(r["lbdtc"], first),
            "test": r["lbtest"], "value": r["lbresn"], "unit": r["lbunit"],
            "value_normalised": r["value_norm"], "unit_normalised": r["unit_norm"],
            "grade": r["grade"], "grade_label": r["grade_label"], "grading_status": r["grading_status"],
            "reconciliation": None if rr is None else {
                "status": rr["status"],
                "matched_ae_seqs": json.loads(rr["matched_ae_seqs"]),
                "requires_human_review": bool(rr["requires_human_review"]),
            },
        })

    def _seq(e):
        try:
            return int(str(e["id"]).split("-")[-1])
        except ValueError:
            return 0

    events.sort(key=lambda e: (e["_sort"], _TYPE_ORDER[e["type"]], _seq(e)))
    for e in events:
        e.pop("_sort")

    counts = {t: sum(1 for e in events if e["type"] == t) for t in _TYPE_ORDER}
    return {
        "usubjid": usubjid,
        "site": subj["siteid"],
        "arm": subj["arm"],
        "first_dose_date": first.isoformat() if first else None,
        "study_day_convention": "Day 1 = first dose date; no Day 0; partial dates give a study_day_range.",
        "counts": counts,
        "potential_gaps": sum(1 for e in events if e["type"] == "LAB" and e["reconciliation"]
                              and e["reconciliation"]["status"] == "UNRECONCILED_GAP"),
        "events": events,
    }
