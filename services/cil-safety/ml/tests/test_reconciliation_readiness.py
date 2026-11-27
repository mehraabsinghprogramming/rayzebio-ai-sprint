"""
Tests for Day 4 reconciliation evaluation readiness (9 scenarios + full lb.csv
denominator scoring) and independent TEST_LOCKED human annotation workflow.

Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

import csv
from pathlib import Path

from ml.evaluation.reconciliation_eval import (
    extract_synthetic_reconciliation_gold,
    load_reconciliation_scenarios,
    prepare_ml_inputs_for_scenario,
    score_reconciliation_predictions,
)
from ml.evaluation.run_locked_test_eval import (
    compute_cohens_kappa,
    main as locked_eval_main,
    prepare_blinded_annotation_workbook,
    run_locked_test_evaluation,
)


def test_all_nine_reconciliation_scenarios_pass_ml_contract_checks(repo_root: Path) -> None:
    """All 9 canonical reconciliation edge-case scenarios pass ML lab/mapping checks."""
    scenarios = load_reconciliation_scenarios(
        repo_root / "ml-proposed-contracts" / "fixtures" / "reconciliation_scenarios.json"
    )
    assert len(scenarios) == 9
    categories = {s["category"] for s in scenarios}
    assert {
        "within_window_boundary",
        "outside_window_miss",
        "wrong_term",
        "wrong_usubjid",
        "multiple_abnormals",
        "ongoing_ae",
        "partial_date",
        "ambiguous_ae",
        "pending_analyte_excluded",
    }.issubset(categories)

    for sc in scenarios:
        res = prepare_ml_inputs_for_scenario(sc)
        assert res["ml_contract_passed"] is True, (sc["scenario_id"], res["mismatches"])


def test_full_lb_denominator_reconciliation_evaluator_guards_pending_and_omissions(
    repo_root: Path,
) -> None:
    """Reconciliation evaluator scores over ALL 45 severe G3+ lb.csv rows and flags gaps on PENDING."""
    lb_path = repo_root / "data" / "synthetic" / "lb.csv"
    gt_path = repo_root / "data" / "ground_truth" / "ground_truth_metadata.json"

    lab_recs, gap_keys, gold_summary = extract_synthetic_reconciliation_gold(
        lb_csv_path=lb_path,
        ground_truth_json_path=gt_path,
        min_grade=3,
    )
    assert gold_summary["total_lb_rows"] == 2400
    assert gold_summary["eligible_severe_rows"] == 45
    assert gold_summary["gold_gaps"] == 15
    assert gold_summary["gold_matched_abnormals"] == 30
    assert gold_summary["pending_excluded_rows"] == 480
    assert gold_summary["all_planted_gaps_in_eligible"] is True

    # Perfect external predictions over all 45 severe rows -> Precision=1.0, Recall=1.0, F1=1.0
    eligible = [r for r in lab_recs if r.eligible_for_reconciliation]
    perfect_preds = [
        {"usubjid": r.usubjid, "lb_seq": r.lb_seq, "is_gap": (r.usubjid, r.lb_seq) in gap_keys}
        for r in eligible
    ]
    perfect_rep = score_reconciliation_predictions(
        lab_records=lab_recs,
        gold_gap_keys=gap_keys,
        predicted_results=perfect_preds,
    )
    assert perfect_rep.full_denominator_verified is True
    assert perfect_rep.precision == 1.0
    assert perfect_rep.recall == 1.0
    assert perfect_rep.f1_score == 1.0
    assert perfect_rep.true_positives == 15
    assert perfect_rep.true_negatives == 30

    # Omitting denominator rows OR predicting gap on PENDING Creatinine fails denominator audit
    pending_row = next(r for r in lab_recs if r.grade.name == "PENDING")
    bad_preds = perfect_preds[:15] + [{"usubjid": pending_row.usubjid, "lb_seq": pending_row.lb_seq, "is_gap": True}]
    bad_rep = score_reconciliation_predictions(
        lab_records=lab_recs,
        gold_gap_keys=gap_keys,
        predicted_results=bad_preds,
    )
    assert bad_rep.full_denominator_verified is False
    assert len(bad_rep.errors) >= 2


def test_locked_test_evaluator_refuses_pending_and_runs_blinded_workflow(tmp_path: Path) -> None:
    """TEST_LOCKED evaluator refuses without >=300 real human labels and validates Kappa/blinded prep."""
    # Empty TEST_LOCKED refuses with non-zero CLI exit code 2
    report_json = tmp_path / "locked_status.json"
    exit_code = locked_eval_main(["--report-json", str(report_json)])
    assert exit_code == 2
    res_pending = run_locked_test_evaluation()
    assert res_pending["ready"] is False
    assert res_pending["status"] == "PENDING_HUMAN_ANNOTATIONS"
    assert res_pending["locked_test_count"] == 0

    # Blinded workbook filters near-duplicates (< 0.90) vs dictionary/dev sets
    wb_csv = tmp_path / "blinded_batch.csv"
    wb_info = prepare_blinded_annotation_workbook(
        [
            "Thrombocytopenia",  # must reject exact dict overlap
            "falling thrombocyte count on cbc",  # must reject V1 overlap
            "unseen patient chest discomfort alpha one",
            "unseen clinical symptom beta two",
        ],
        wb_csv,
    )
    assert wb_info["accepted_blinded_count"] == 2
    assert wb_info["rejected_near_duplicate_or_empty"] == 2

    # Inter-annotator Cohen's kappa calculation
    assert compute_cohens_kappa(["A", "B", "A", "C"], ["A", "B", "A", "C"]) == 1.0
    kappa = compute_cohens_kappa(["A", "A", "B", "B"], ["A", "B", "B", "B"])
    assert kappa is not None and 0.0 < kappa < 1.0

    # Forged/unverified CSV rows MUST still be refused cleanly
    bad_csv = tmp_path / "unverified.csv"
    with open(bad_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "verbatim", "annotator_id", "gold_term_id", "gold_preferred_term",
                "split", "is_ai_generated", "is_human_verified", "annotation_date", "ambiguous",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "verbatim": "unseen event string xyz 123",
                "annotator_id": "clinician-01",
                "gold_term_id": "CIL-GE-001",
                "gold_preferred_term": "Fatigue",
                "split": "TEST_LOCKED",
                "is_ai_generated": "True",
                "is_human_verified": "False",
                "annotation_date": "2026-11-27",
                "ambiguous": "False",
            }
        )
    bad_eval = run_locked_test_evaluation(annotations_csv=bad_csv)
    assert bad_eval["ready"] is False
