"""Reconciliation engine: unit rules, Mehraab's 9 edge-case scenarios, and full-data scoring."""

from __future__ import annotations

from datetime import date

import pytest

from app.reconciliation import engine
from app.reconciliation.dates import parse_date_range, study_day
from app.reconciliation.evaluation import run_shared_scenario, score_database
from ml.evaluation.reconciliation_eval import load_reconciliation_scenarios


# ---------------------------------------------------------------- dates
def test_partial_month_is_a_range_not_imputed():
    r = parse_date_range("2024-02")
    assert (r.earliest, r.latest, r.precision) == (date(2024, 2, 1), date(2024, 2, 29), "month")
    assert r.is_partial


@pytest.mark.parametrize("raw", ["", None, "2024-13-01", "not-a-date", "2024/05/01"])
def test_invalid_or_empty_dates_return_none(raw):
    assert parse_date_range(raw) is None


def test_study_day_has_no_day_zero():
    first = date(2024, 5, 15)
    assert study_day(date(2024, 5, 15), first) == 1
    assert study_day(date(2024, 5, 16), first) == 2
    assert study_day(date(2024, 5, 14), first) == -1


# ---------------------------------------------------------------- engine rules
def _lab(dtc="2024-05-10", grade=3, target="CIL-AE-001", subj="S1", eligible=True, unresolved=False):
    return engine.LabInput("L1", subj, dtc, grade, eligible, unresolved, target)


def _ae(start, end="", term="CIL-AE-001", subj="S1", confirmed=True, cands=()):
    return engine.AEInput("A1", subj, start, end, term if confirmed else None, cands, confirmed, not end)


@pytest.mark.parametrize(
    "start,end,expected",
    [
        ("2024-05-17", "2024-05-20", engine.MATCHED),          # +7 boundary inclusive
        ("2024-05-18", "2024-05-20", engine.UNRECONCILED_GAP),  # +8 outside
        ("2024-04-20", "2024-05-03", engine.MATCHED),          # ended 7 days before lab
        ("2024-04-20", "2024-05-02", engine.UNRECONCILED_GAP),  # ended 8 days before lab
    ],
)
def test_window_boundaries(start, end, expected):
    assert engine.reconcile_lab(_lab(), [_ae(start, end)]).status == expected


def test_never_matches_another_subjects_ae():
    res = engine.reconcile_lab(_lab(subj="S1"), [_ae("2024-05-10", subj="S2")])
    assert res.status == engine.UNRECONCILED_GAP and res.is_gap is True


def test_unconfirmed_ae_with_unrelated_candidates_does_not_block_gap():
    ae = _ae("2024-05-10", confirmed=False, cands=("CIL-GI-001",))
    assert engine.reconcile_lab(_lab(), [ae]).status == engine.UNRECONCILED_GAP


def test_unconfirmed_ae_with_target_candidate_waits_for_confirmation():
    ae = _ae("2024-05-10", confirmed=False, cands=("CIL-AE-001", "CIL-GI-001"))
    res = engine.reconcile_lab(_lab(), [ae])
    assert res.status == engine.PENDING_AE_CONFIRMATION and res.is_gap is None


def test_pending_grade_and_below_threshold_are_not_flagged():
    assert engine.reconcile_lab(_lab(grade=-2, eligible=False), []).status == engine.EXCLUDED_PENDING_CLARIFICATION
    assert engine.reconcile_lab(_lab(grade=2, eligible=False), []).status == engine.NOT_ELIGIBLE


# ---------------------------------------------------------------- shared scenarios
@pytest.mark.parametrize("scenario", load_reconciliation_scenarios(), ids=lambda s: s["scenario_id"])
def test_shared_reconciliation_scenarios(scenario):
    res, exp = run_shared_scenario(scenario), scenario["expected"]
    assert res.status == exp["expected_reconciliation_status"]
    assert res.is_gap == exp["is_gap"]
    assert res.requires_human_review == exp["requires_human_review"]
    if "matched_ae_seqs" in exp:
        assert list(res.matched_ae_seqs) == exp["matched_ae_seqs"]


# ---------------------------------------------------------------- full synthetic study
def test_full_study_reconciliation_against_planted_gaps(client, settings, study_dirs):
    """Scores the persisted engine output over ALL severe labs with Mehraab's independent scorer.

    Strict mode: only UNRECONCILED_GAP counts as a predicted gap. Pending/indeterminate
    rows are routed to human review and counted as not-a-gap here.
    """
    result = score_database(settings.database_path, study_dirs["synthetic"] / "lb.csv",
                            study_dirs["ground_truth"] / "ground_truth_metadata.json")
    strict, review = result["scores"]["strict"], result["scores"]["flagged_for_review"]

    assert result["gold_summary"]["eligible_severe_rows"] == 45 and result["gold_summary"]["gold_gaps"] == 15
    assert strict["full_denominator_verified"], strict["errors"]
    assert strict["recall"] == 1.0          # no planted missing AE is missed
    assert strict["precision"] >= 0.9       # measured 1.0 on seed 42 (docs/reconciliation-evaluation.json)
    assert review["recall"] == 1.0          # routing to review never hides a gap
