"""
Evaluation Architecture — Day 2 Design
Author: Mehraab Singh (ML Owner)

DATA SPLIT POLICY:
- Training: ~60% of labelled verbatims
- Validation: ~20% (for threshold selection, NOT model tuning)
- Test (locked): ~20% minimum 300 hand-labelled verbatims

LEAKAGE PREVENTION:
- Near-duplicate detection before splitting (RapidFuzz similarity >= 0.90)
- Locked test set must not be used for dictionary synonyms or training
- Ground truth labels stored separately and not passed as model input
- All TEST_LOCKED records must be human-verified (is_human_verified == True)

ANNOTATION TEMPLATE: see evaluation/annotation_template.csv
METRICS TO REPORT: top-1 accuracy, top-3 accuracy, per-class F1,
                   auto-coding coverage, human-review rate,
                   reconciliation precision/recall

THRESHOLD SELECTION:
- Confidence threshold for AUTO_CODED vs REVIEW_REQUIRED selected on
  validation set only, maximising auto-coding coverage subject to:
    top-1 accuracy >= 0.95 at threshold
- Threshold selection must be re-run if training data changes.
- Per-SOC thresholds are possible but require approval (see clarifications.md Q5).

ANNOTATION PROCESS:
1. Sample verbatims from synthetic + pilot data.
2. Assign to annotators via annotation_template.csv.
3. Each row: single annotator proposes gold_term_id (internal CIL-* term ID).
4. Adjudicator reviews all ambiguous=True rows.
5. is_human_verified = True only after adjudicator sign-off.
6. Near-duplicate detection run before final split assignment.

SPLIT ASSIGNMENT RULES:
- Never assign near-duplicates (RapidFuzz >= 0.90) to both train/val and test.
- TEST_LOCKED rows are frozen after initial assignment — no re-labelling
  may change their split without invalidating test results.
- AWAITING_ANNOTATION rows are excluded from all metrics until verified.
"""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Optional, Sequence, Union

from pydantic import BaseModel, Field, field_validator
from rapidfuzz import fuzz

from ml.preprocessing import normalize_verbatim


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SplitType(str, Enum):
    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    TEST_LOCKED = "TEST_LOCKED"
    AWAITING_ANNOTATION = "AWAITING_ANNOTATION"


# ---------------------------------------------------------------------------
# Metric & split targets (documentation constants)
# ---------------------------------------------------------------------------

TARGET_TOP1_ACCURACY = 0.95         # minimum at AUTO_CODED threshold
TARGET_TOP3_ACCURACY = 0.98         # aspirational
TARGET_AUTO_CODING_COVERAGE = 0.70  # proportion coded without human review
MAX_HUMAN_REVIEW_RATE = 0.30        # complement of above

NEAR_DUPLICATE_THRESHOLD = 0.90     # RapidFuzz ratio above which records are near-duplicates

MIN_TEST_SET_SIZE = 300             # minimum hand-labelled verbatims in locked test set
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20
TEST_FRACTION = 0.20


# ---------------------------------------------------------------------------
# Pydantic v2 Models
# ---------------------------------------------------------------------------

class AnnotationRecord(BaseModel):
    """
    One annotated verbatim record.

    Fields
    ------
    verbatim : str
        Raw verbatim as recorded in the trial database.
    annotator_id : str
        Identifier of the human annotator (e.g. "annotator-01").
    gold_term_id : Optional[str]
        Internal ``CIL-*`` term ID selected by the annotator. None while awaiting annotation.
    gold_preferred_term : Optional[str]
        Human-readable preferred clinical term corresponding to ``gold_term_id``.
    split : SplitType
        Dataset partition (TRAIN / VALIDATION / TEST_LOCKED / AWAITING_ANNOTATION).
    is_ai_generated : bool
        True if the gold label was proposed by an ML model (must be human-verified).
    is_human_verified : bool
        True only if a human annotator (or adjudicator) has confirmed the label.
    annotation_date : Optional[str]
        ISO 8601 date string when annotation was completed. None if pending.
    ambiguous : bool
        True if the verbatim is ambiguous (e.g. compound abbreviation "N/V").
    ambiguity_note : Optional[str]
        Free-text explanation of the ambiguity.
    is_duplicate : bool
        True if near-duplicate detection flagged this record.
    near_duplicate_of : Optional[str]
        Verbatim of the original record this is a near-duplicate of.
    """

    verbatim: str = Field(..., min_length=1)
    annotator_id: str = Field(..., min_length=1)
    gold_term_id: Optional[str] = None
    gold_preferred_term: Optional[str] = None
    split: SplitType
    is_ai_generated: bool
    is_human_verified: bool
    annotation_date: Optional[str] = None
    ambiguous: bool = False
    ambiguity_note: Optional[str] = None
    is_duplicate: bool = False
    near_duplicate_of: Optional[str] = None

    @field_validator("verbatim", "annotator_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace-only")
        return value


class NearDuplicatePair(BaseModel):
    """Pair of records whose normalised verbatims are exact or near-duplicates."""

    index_a: int = Field(..., ge=0)
    index_b: int = Field(..., ge=0)
    verbatim_a: str
    verbatim_b: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    is_exact: bool
    split_a: Optional[SplitType] = None
    split_b: Optional[SplitType] = None


class LeakageViolation(BaseModel):
    """Single leakage violation involving a TEST_LOCKED record."""

    source_split: str = Field(..., description='"TRAIN", "VALIDATION", or "DICTIONARY".')
    test_verbatim: str
    matched_string: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    is_exact: bool


class SplitIntegrityReport(BaseModel):
    """Summary of split leakage and human-verification checks."""

    passed: bool
    total_records: int = Field(..., ge=0)
    split_counts: dict[str, int] = Field(default_factory=dict)
    train_val_test_leaks: list[LeakageViolation] = Field(default_factory=list)
    dictionary_leaks: list[LeakageViolation] = Field(default_factory=list)
    unverified_test_records: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Leakage-prevention helpers
# ---------------------------------------------------------------------------

def _validate_threshold(threshold: float) -> None:
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold!r}")


def detect_near_duplicates(
    records: Sequence[Union[AnnotationRecord, str]],
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> list[NearDuplicatePair]:
    """
    Identify exact and near-duplicate verbatim pairs using RapidFuzz.

    Parameters
    ----------
    records:
        Sequence of :class:`AnnotationRecord` instances (or raw strings).
    threshold:
        Similarity threshold in ``[0.0, 1.0]`` (default ``0.90``).

    Returns
    -------
    list[NearDuplicatePair]
        All unordered pairs ``(i, j)`` with ``i < j`` whose normalised
        ``rapidfuzz.fuzz.ratio / 100.0 >= threshold``.
    """
    _validate_threshold(threshold)

    raw_texts: list[str] = []
    norm_texts: list[str] = []
    splits: list[Optional[SplitType]] = []

    for rec in records:
        if isinstance(rec, AnnotationRecord):
            raw = rec.verbatim
            split = rec.split
        else:
            raw = str(rec)
            split = None
        raw_texts.append(raw)
        norm_texts.append(normalize_verbatim(raw))
        splits.append(split)

    pairs: list[NearDuplicatePair] = []
    n = len(records)
    for i in range(n):
        norm_a = norm_texts[i]
        for j in range(i + 1, n):
            norm_b = norm_texts[j]
            sim = fuzz.ratio(norm_a, norm_b) / 100.0
            if sim >= threshold:
                pairs.append(
                    NearDuplicatePair(
                        index_a=i,
                        index_b=j,
                        verbatim_a=raw_texts[i],
                        verbatim_b=raw_texts[j],
                        similarity=round(sim, 4),
                        is_exact=(norm_a == norm_b),
                        split_a=splits[i],
                        split_b=splits[j],
                    )
                )

    return pairs


def validate_split_integrity(
    records: Sequence[AnnotationRecord],
    dictionary_strings: Sequence[str] = (),
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> SplitIntegrityReport:
    """
    Validate split integrity and leakage safeguards for annotated datasets.

    Checks enforced:
    (a) Zero exact/near-duplicate leakage between ``TEST_LOCKED`` and
        ``TRAIN`` / ``VALIDATION``.
    (b) Zero exact/near-duplicate leakage between ``TEST_LOCKED`` and
        ``dictionary_strings`` (e.g. dictionary preferred terms / synonyms).
    (c) Every ``TEST_LOCKED`` record has ``is_human_verified == True`` (never
        unverified AI-proposed labels) and a non-empty ``gold_term_id``.
    """
    _validate_threshold(threshold)

    counts = Counter(r.split.value for r in records)
    test_records = [r for r in records if r.split == SplitType.TEST_LOCKED]
    train_val_records = [
        r for r in records if r.split in (SplitType.TRAIN, SplitType.VALIDATION)
    ]

    train_val_test_leaks: list[LeakageViolation] = []
    dictionary_leaks: list[LeakageViolation] = []
    unverified_test_records: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    # Pre-normalise dictionary strings (preserving original for reporting)
    dedup_dict: list[tuple[str, str]] = []
    seen_dict_norm: set[str] = set()
    for raw_d in dictionary_strings:
        if not raw_d or not str(raw_d).strip():
            continue
        norm_d = normalize_verbatim(str(raw_d))
        if norm_d not in seen_dict_norm:
            seen_dict_norm.add(norm_d)
            dedup_dict.append((str(raw_d), norm_d))

    # (a) Cross-split leakage: TEST_LOCKED vs TRAIN / VALIDATION
    for t_rec in test_records:
        norm_t = normalize_verbatim(t_rec.verbatim)
        for tv_rec in train_val_records:
            norm_tv = normalize_verbatim(tv_rec.verbatim)
            sim = fuzz.ratio(norm_t, norm_tv) / 100.0
            if sim >= threshold:
                train_val_test_leaks.append(
                    LeakageViolation(
                        source_split=tv_rec.split.value,
                        test_verbatim=t_rec.verbatim,
                        matched_string=tv_rec.verbatim,
                        similarity=round(sim, 4),
                        is_exact=(norm_t == norm_tv),
                    )
                )

    # (b) Dictionary leakage: TEST_LOCKED vs dictionary_strings
    for t_rec in test_records:
        norm_t = normalize_verbatim(t_rec.verbatim)
        for raw_d, norm_d in dedup_dict:
            sim = fuzz.ratio(norm_t, norm_d) / 100.0
            if sim >= threshold:
                dictionary_leaks.append(
                    LeakageViolation(
                        source_split="DICTIONARY",
                        test_verbatim=t_rec.verbatim,
                        matched_string=raw_d,
                        similarity=round(sim, 4),
                        is_exact=(norm_t == norm_d),
                    )
                )

    # (c) Human verification requirement for TEST_LOCKED
    for t_rec in test_records:
        if not t_rec.is_human_verified:
            detail = (
                f"{t_rec.verbatim!r} (is_ai_generated={t_rec.is_ai_generated}, "
                f"is_human_verified={t_rec.is_human_verified})"
            )
            unverified_test_records.append(detail)
            errors.append(
                f"TEST_LOCKED record {t_rec.verbatim!r} is not human-verified "
                "(unverified AI labels are forbidden in locked test set)."
            )
        elif not t_rec.gold_term_id or not t_rec.gold_term_id.strip():
            detail = f"{t_rec.verbatim!r} (missing gold_term_id)"
            unverified_test_records.append(detail)
            errors.append(
                f"TEST_LOCKED record {t_rec.verbatim!r} is missing gold_term_id."
            )

    if train_val_test_leaks:
        errors.append(
            f"Detected {len(train_val_test_leaks)} exact/near-duplicate leak(s) "
            "between TEST_LOCKED and TRAIN/VALIDATION."
        )

    if dictionary_leaks:
        errors.append(
            f"Detected {len(dictionary_leaks)} exact/near-duplicate leak(s) "
            "between TEST_LOCKED and dictionary strings."
        )

    if len(test_records) < MIN_TEST_SET_SIZE:
        warnings.append(
            f"TEST_LOCKED currently has {len(test_records)} record(s); "
            f"production target requires at least {MIN_TEST_SET_SIZE} hand-labelled verbatims."
        )

    passed = (
        len(train_val_test_leaks) == 0
        and len(dictionary_leaks) == 0
        and len(unverified_test_records) == 0
    )

    return SplitIntegrityReport(
        passed=passed,
        total_records=len(records),
        split_counts=dict(counts),
        train_val_test_leaks=train_val_test_leaks,
        dictionary_leaks=dictionary_leaks,
        unverified_test_records=unverified_test_records,
        errors=errors,
        warnings=warnings,
    )


__all__ = [
    "SplitType",
    "TARGET_TOP1_ACCURACY",
    "TARGET_TOP3_ACCURACY",
    "TARGET_AUTO_CODING_COVERAGE",
    "MAX_HUMAN_REVIEW_RATE",
    "NEAR_DUPLICATE_THRESHOLD",
    "MIN_TEST_SET_SIZE",
    "TRAIN_FRACTION",
    "VAL_FRACTION",
    "TEST_FRACTION",
    "AnnotationRecord",
    "NearDuplicatePair",
    "LeakageViolation",
    "SplitIntegrityReport",
    "detect_near_duplicates",
    "validate_split_integrity",
]
