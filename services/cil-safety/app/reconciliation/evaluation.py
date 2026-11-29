"""Evaluate the reconciliation engine with Mehraab's independent scorer.

Used by tests and by scripts/evaluate_reconciliation.py. Reads planted ground truth,
so it is an *evaluation* tool only; the running service never imports it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from app.reconciliation import engine
from ml.evaluation.reconciliation_eval import (
    extract_synthetic_reconciliation_gold,
    load_reconciliation_scenarios,
    score_reconciliation_predictions,
)
from ml.lab import prepare_lab_reconciliation_outputs

FLAGGED_FOR_REVIEW = {engine.UNRECONCILED_GAP, engine.PENDING_AE_CONFIRMATION, engine.INDETERMINATE_PARTIAL_DATE}


def run_shared_scenario(scenario: dict[str, Any]) -> engine.ReconciliationResult:
    """Run one fixture scenario (ml-proposed-contracts/fixtures/reconciliation_scenarios.json)."""
    lbs = [scenario["lb_record"], *scenario.get("companion_lb_records", [])]
    recs = prepare_lab_reconciliation_outputs(lbs, min_grade=3)
    labs = [engine.LabInput(r.lb_seq, r.usubjid, r.lbdtc, int(r.grade), r.eligible_for_reconciliation,
                            r.is_unresolved, r.matching_term_id) for r in recs]
    aes = []
    for a in scenario["candidate_ae_records"]:
        confirmed = bool(a.get("CODED_TERM_ID")) and a.get("REVIEW_STATUS") in ("AUTO_CODED", "CONFIRMED")
        aes.append(engine.AEInput(
            a["AESEQ"], a["USUBJID"], a.get("AESTDTC", ""), a.get("AEENDTC") or "",
            a.get("CODED_TERM_ID") if confirmed else None, (), confirmed,
            a.get("AEONGO") == "Y" or not a.get("AEENDTC"),
        ))
    return engine.reconcile(labs, aes)[0]


def scenario_report() -> list[dict[str, Any]]:
    out = []
    for s in load_reconciliation_scenarios():
        res, exp = run_shared_scenario(s), s["expected"]
        passed = (res.status == exp["expected_reconciliation_status"] and res.is_gap == exp["is_gap"]
                  and res.requires_human_review == exp["requires_human_review"]
                  and ("matched_ae_seqs" not in exp or list(res.matched_ae_seqs) == exp["matched_ae_seqs"]))
        out.append({"scenario_id": s["scenario_id"], "expected": exp["expected_reconciliation_status"],
                    "actual": res.status, "passed": passed})
    return out


def score_database(database_path: str, lb_csv: Path, ground_truth_json: Path) -> dict[str, Any]:
    """Score persisted reconciliation_results over ALL severe labs, in two modes."""
    labs, gold, summary = extract_synthetic_reconciliation_gold(
        lb_csv_path=lb_csv, ground_truth_json_path=ground_truth_json)
    conn = sqlite3.connect(database_path)
    try:
        rows = conn.execute("SELECT usubjid, lbseq, status FROM reconciliation_results").fetchall()
    finally:
        conn.close()
    scored = [(u, s, st) for u, s, st in rows if not st.startswith("EXCLUDED")]
    modes = {
        "strict": lambda st: st == engine.UNRECONCILED_GAP,
        "flagged_for_review": lambda st: st in FLAGGED_FOR_REVIEW,
    }
    reports = {}
    for name, is_gap in modes.items():
        preds = [{"usubjid": u, "lb_seq": s, "is_gap": is_gap(st)} for u, s, st in scored]
        reports[name] = score_reconciliation_predictions(
            lab_records=labs, gold_gap_keys=gold, predicted_results=preds).to_dict()
    status_counts: dict[str, int] = {}
    for _, _, st in rows:
        status_counts[st] = status_counts.get(st, 0) + 1
    return {"gold_summary": summary, "status_counts": status_counts, "scores": reports}
