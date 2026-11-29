"""Lab-to-AE reconciliation engine (Service Owner scope).

Question answered for every severe lab (CTCAE grade >= 3, as marked eligible by the
ML lab grader): is there a matching adverse event for the same subject, coded to the
lab's expected term, whose interval overlaps the lab date within +/- N days
(default 7)?

The AE "interval" is [AESTDTC - N, AEENDTC + N]. An ongoing AE (empty AEENDTC) is
open-ended. Output is a *potential gap* for physician review, never a diagnosis.

Statuses
--------
MATCHED                          coded AE certainly overlaps the window
UNRECONCILED_GAP                 no AE for the subject can overlap -> potential missing AE
INDETERMINATE_PARTIAL_DATE       overlap depends on a missing day/month; human review
PENDING_AE_CONFIRMATION          only an unconfirmed (review-pending) AE could match
EXCLUDED_PENDING_CLARIFICATION   grade is PENDING (e.g. creatinine, no thresholds)
EXCLUDED_UNRESOLVED              lab could not be graded (unsupported unit, bad LLN)
NOT_ELIGIBLE                     grade < 3; nothing to reconcile
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Optional, Sequence

from app.reconciliation.dates import parse_date_range

MATCHED = "MATCHED"
UNRECONCILED_GAP = "UNRECONCILED_GAP"
INDETERMINATE_PARTIAL_DATE = "INDETERMINATE_PARTIAL_DATE"
PENDING_AE_CONFIRMATION = "PENDING_AE_CONFIRMATION"
EXCLUDED_PENDING_CLARIFICATION = "EXCLUDED_PENDING_CLARIFICATION"
EXCLUDED_UNRESOLVED = "EXCLUDED_UNRESOLVED"
NOT_ELIGIBLE = "NOT_ELIGIBLE"

PENDING_GRADE = -2

_OPEN_END = date.max


@dataclass(frozen=True)
class LabInput:
    lb_seq: str
    usubjid: str
    lbdtc: str
    grade: int
    eligible: bool
    is_unresolved: bool
    target_term_id: Optional[str]


@dataclass(frozen=True)
class AEInput:
    ae_seq: str
    usubjid: str
    aestdtc: str
    aeendtc: str
    # Effective code: confirmed by a physician, or auto-coded above threshold.
    confirmed_term_id: Optional[str]
    # Candidate term ids when the code is still awaiting review (empty if none known).
    candidate_term_ids: tuple[str, ...] = ()
    is_confirmed: bool = True
    is_ongoing: bool = False


@dataclass(frozen=True)
class ReconciliationResult:
    lb_seq: str
    usubjid: str
    status: str
    is_gap: Optional[bool]
    target_term_id: Optional[str]
    matched_ae_seqs: tuple[str, ...]
    requires_human_review: bool
    rationale: str


@dataclass
class _Interval:
    start_lo: date
    start_hi: date
    end_lo: date
    end_hi: date


def _ae_interval(ae: AEInput) -> Optional[_Interval]:
    start = parse_date_range(ae.aestdtc)
    if start is None:
        return None
    end = parse_date_range(ae.aeendtc)
    if ae.is_ongoing or end is None:
        # Ongoing (not resolved at data cut): the AE is present from start onward, so any
        # later lab certainly overlaps. Clinical review is still prompted by the gap flags.
        end_lo = end_hi = _OPEN_END
    else:
        end_lo, end_hi = end.earliest, end.latest
    return _Interval(start.earliest, start.latest, max(end_lo, start.earliest), end_hi)


def _shift(d: date, days: int) -> date:
    if d == _OPEN_END:
        return d
    try:
        return d + timedelta(days=days)
    except OverflowError:
        return date.max if days > 0 else date.min


def _overlap(lab_lo: date, lab_hi: date, iv: _Interval, window: int) -> tuple[bool, bool]:
    """Return (certain, possible) overlap of lab date range with AE window."""
    # Certain: every possible lab day falls inside every possible AE window.
    certain = lab_lo >= _shift(iv.start_hi, -window) and lab_hi <= _shift(iv.end_lo, window)
    # Possible: some lab day falls inside some AE window.
    possible = lab_hi >= _shift(iv.start_lo, -window) and lab_lo <= _shift(iv.end_hi, window)
    return certain, possible


def reconcile_lab(lab: LabInput, subject_aes: Iterable[AEInput], window_days: int = 7) -> ReconciliationResult:
    def result(status, is_gap, matched=(), review=True, why=""):
        return ReconciliationResult(
            lab.lb_seq, lab.usubjid, status, is_gap, lab.target_term_id, tuple(matched), review, why
        )

    if lab.grade == PENDING_GRADE:
        return result(EXCLUDED_PENDING_CLARIFICATION, None,
                      why="Grade pending clarification (no approved thresholds); excluded from reconciliation.")
    if lab.is_unresolved:
        return result(EXCLUDED_UNRESOLVED, None,
                      why="Lab could not be graded (unsupported unit or invalid LLN); excluded.")
    if not lab.eligible:
        return result(NOT_ELIGIBLE, None, review=False, why="Grade below 3; not reconciled.")

    lab_range = parse_date_range(lab.lbdtc)
    if lab_range is None:
        return result(INDETERMINATE_PARTIAL_DATE, None, why="Lab collection date missing or invalid.")

    # Never cross subjects, even if a caller passes extra rows.
    aes = [a for a in subject_aes if a.usubjid == lab.usubjid]

    certain_matches: list[str] = []
    possible_matches: list[str] = []
    pending_matches: list[str] = []
    for ae in aes:
        iv = _ae_interval(ae)
        if iv is None:
            continue
        certain, possible = _overlap(lab_range.earliest, lab_range.latest, iv, window_days)
        if not possible:
            continue
        if ae.is_confirmed:
            if ae.confirmed_term_id and ae.confirmed_term_id == lab.target_term_id:
                (certain_matches if certain else possible_matches).append(ae.ae_seq)
        else:
            # Unconfirmed code: only blocks a gap if it could plausibly be the target term.
            if not ae.candidate_term_ids or lab.target_term_id in ae.candidate_term_ids:
                pending_matches.append(ae.ae_seq)

    if certain_matches:
        return result(MATCHED, False, certain_matches, review=False,
                      why=f"Coded AE overlaps lab date within +/-{window_days} days.")
    if possible_matches:
        return result(INDETERMINATE_PARTIAL_DATE, None, possible_matches,
                      why="A matching AE exists but overlap depends on a partial date; not imputed.")
    if pending_matches:
        return result(PENDING_AE_CONFIRMATION, None, pending_matches,
                      why="Only an AE awaiting coding review could match; confirm the code first.")
    return result(UNRECONCILED_GAP, True,
                  why=f"No AE coded {lab.target_term_id} for this subject within +/-{window_days} days. "
                      "Potential missing AE report; requires physician review.")


def reconcile(labs: Sequence[LabInput], aes: Sequence[AEInput], window_days: int = 7) -> list[ReconciliationResult]:
    by_subject: dict[str, list[AEInput]] = {}
    for ae in aes:
        by_subject.setdefault(ae.usubjid, []).append(ae)
    return [reconcile_lab(lab, by_subject.get(lab.usubjid, []), window_days) for lab in labs]
