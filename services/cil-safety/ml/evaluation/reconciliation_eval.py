"""
Reconciliation evaluation readiness benchmark and ground-truth scoring suite.

Author: Mehraab Singh (ML Owner)

Scope note:
- Tanmay (Service Owner) owns and implements the production reconciliation engine.
- Mehraab (ML Owner) owns this independent evaluation framework, edge-case scenario
  benchmark, and full-denominator ``lb.csv`` precision/recall scorer ready to evaluate
  Tanmay's service output as soon as the reconciliation engine is delivered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import pandas as pd

from ml.lab import (
    ANALYTE_AE_MAPPING,
    CTCAEGrade,
    LabReconciliationRecord,
    prepare_lab_reconciliation_outputs,
)


@dataclass(frozen=True)
class ReconciliationScoreReport:
    """Precision, recall, F1, and denominator integrity summary for reconciliation outputs."""

    total_lb_rows_checked: int
    eligible_severe_rows_evaluated: int
    pending_or_unresolved_excluded: int
    gold_gap_count: int
    gold_matched_count: int
    predicted_gap_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    full_denominator_verified: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_reconciliation_scenarios(
    fixture_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """Load the 9 canonical reconciliation edge-case scenarios from JSON fixture."""
    if fixture_path is None:
        resolved = (
            Path(__file__).resolve().parents[4]
            / "ml-proposed-contracts"
            / "fixtures"
            / "reconciliation_scenarios.json"
        )
    else:
        resolved = Path(fixture_path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    return list(payload["scenarios"])


def prepare_ml_inputs_for_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """
    Run ONLY the ML Owner preprocessing/lab-grading outputs for a scenario without
    implementing the Service Owner's full reconciliation matching engine.

    Verifies exact ML lab grading grade, unit normalisation, target ``CIL-*`` AE mapping,
    partial-date flags, and pending/unresolved exclusion flags against ``scenario['expected']``.
    """
    lb_rows = [scenario["lb_record"]] + list(scenario.get("companion_lb_records", []))
    lab_recs = prepare_lab_reconciliation_outputs(lb_rows, min_grade=3)
    primary = lab_recs[0]
    exp = scenario["expected"]

    mismatches: list[str] = []
    if primary.eligible_for_reconciliation != exp["eligible_for_reconciliation"]:
        mismatches.append(
            f"eligible_for_reconciliation={primary.eligible_for_reconciliation} != {exp['eligible_for_reconciliation']}"
        )
    if int(primary.grade) != int(exp["expected_lab_grade"]):
        mismatches.append(f"grade={int(primary.grade)} != {exp['expected_lab_grade']}")
    if exp["expected_target_term_id"] is not None and primary.matching_term_id != exp["expected_target_term_id"]:
        mismatches.append(
            f"matching_term_id={primary.matching_term_id} != {exp['expected_target_term_id']}"
        )
    if "is_partial_date" in exp and primary.is_partial_date != exp["is_partial_date"]:
        mismatches.append(f"is_partial_date={primary.is_partial_date} != {exp['is_partial_date']}")

    return {
        "scenario_id": scenario["scenario_id"],
        "category": scenario["category"],
        "ml_primary_lab_output": primary.to_dict(),
        "ml_all_lab_outputs": [r.to_dict() for r in lab_recs],
        "expected": exp,
        "ml_contract_passed": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def extract_synthetic_reconciliation_gold(
    *,
    lb_csv_path: Union[str, Path],
    ground_truth_json_path: Union[str, Path],
    min_grade: int = 3,
) -> tuple[list[LabReconciliationRecord], set[tuple[str, str]], dict[str, Any]]:
    """
    Extract the complete full-denominator evaluation truth over ALL rows in ``lb.csv``.

    Returns
    -------
    - All ``LabReconciliationRecord`` items for ``lb.csv`` (2,400 rows)
    - Set of ``(USUBJID, str(LBSEQ))`` pairs belonging to the true unresolved gaps (15 rows)
    - Diagnostic counts proving all 45 severe abnormalities (15 gaps + 30 matched) are covered.
    """
    lb_df = pd.read_csv(lb_csv_path, keep_default_na=False)
    gt = json.loads(Path(ground_truth_json_path).read_text(encoding="utf-8"))

    lab_recs = prepare_lab_reconciliation_outputs(lb_df, min_grade=min_grade)
    gap_keys = {
        (str(g["USUBJID"]), str(g["LBSEQ"])) for g in gt.get("planted_reconciliation_gaps", [])
    }

    eligible_keys = {
        (r.usubjid, str(r.lb_seq)) for r in lab_recs if r.eligible_for_reconciliation
    }
    pending_count = sum(1 for r in lab_recs if r.grade == CTCAEGrade.PENDING)

    summary = {
        "total_lb_rows": len(lab_recs),
        "eligible_severe_rows": len(eligible_keys),
        "gold_gaps": len(gap_keys),
        "gold_matched_abnormals": len(eligible_keys - gap_keys),
        "pending_excluded_rows": pending_count,
        "all_planted_gaps_in_eligible": gap_keys.issubset(eligible_keys),
    }
    return lab_recs, gap_keys, summary


def score_reconciliation_predictions(
    *,
    lab_records: Sequence[LabReconciliationRecord],
    gold_gap_keys: set[tuple[str, str]],
    predicted_results: Sequence[dict[str, Any]],
) -> ReconciliationScoreReport:
    """
    Score an external reconciliation engine's predictions over the FULL ``lb.csv``
    eligible denominator (all Grade >= min_grade non-PENDING rows), not solely the
    15 positive gap records.

    Each item in *predicted_results* must include ``usubjid``, ``lb_seq``, and
    boolean ``is_gap`` (plus optional ``reconciliation_status``).
    """
    pred_map: dict[tuple[str, str], bool] = {}
    for row in predicted_results:
        key = (str(row["usubjid"]), str(row["lb_seq"]))
        pred_map[key] = bool(row["is_gap"])

    eligible = [r for r in lab_records if r.eligible_for_reconciliation]
    excluded = [r for r in lab_records if r.is_unresolved]

    tp = fp = fn = tn = 0
    errors: list[str] = []

    # Check if external engine mistakenly emitted gap flags on excluded PENDING rows
    for r in excluded:
        key = (r.usubjid, str(r.lb_seq))
        if pred_map.get(key) is True:
            errors.append(
                f"Engine emitted false gap on excluded/pending record {key} ({r.grading_status.value})."
            )

    missing_preds = 0
    for r in eligible:
        key = (r.usubjid, str(r.lb_seq))
        if key not in pred_map:
            missing_preds += 1
            continue
        is_gold_gap = key in gold_gap_keys
        is_pred_gap = pred_map[key]
        if is_gold_gap and is_pred_gap:
            tp += 1
        elif (not is_gold_gap) and is_pred_gap:
            fp += 1
        elif is_gold_gap and (not is_pred_gap):
            fn += 1
        else:
            tn += 1

    if missing_preds > 0:
        errors.append(
            f"External predictions omitted {missing_preds}/{len(eligible)} eligible abnormal lab rows "
            "(full lb.csv denominator required)."
        )

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )

    return ReconciliationScoreReport(
        total_lb_rows_checked=len(lab_records),
        eligible_severe_rows_evaluated=len(eligible),
        pending_or_unresolved_excluded=len(excluded),
        gold_gap_count=tp + fn,
        gold_matched_count=fp + tn,
        predicted_gap_count=tp + fp,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        full_denominator_verified=(missing_preds == 0 and len(errors) == 0),
        errors=tuple(errors),
    )


__all__ = [
    "ReconciliationScoreReport",
    "extract_synthetic_reconciliation_gold",
    "load_reconciliation_scenarios",
    "prepare_ml_inputs_for_scenario",
    "score_reconciliation_predictions",
]
