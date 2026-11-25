"""
Evaluation and leakage-prevention sub-package for CIL Safety ML.

Day 2: Data split policy, annotation schema (`plan.py`), and annotation template.
Day 3: Automated evaluation runner and locked test-set metrics reporting.
"""

from .plan import (
    MAX_HUMAN_REVIEW_RATE,
    MIN_TEST_SET_SIZE,
    NEAR_DUPLICATE_THRESHOLD,
    TARGET_AUTO_CODING_COVERAGE,
    TARGET_TOP1_ACCURACY,
    TARGET_TOP3_ACCURACY,
    TEST_FRACTION,
    TRAIN_FRACTION,
    VAL_FRACTION,
    AnnotationRecord,
    LeakageViolation,
    NearDuplicatePair,
    ReconciliationEvalCriteria,
    SplitIntegrityReport,
    SplitType,
    check_locked_test_readiness,
    detect_near_duplicates,
    validate_split_integrity,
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
    "ReconciliationEvalCriteria",
    "detect_near_duplicates",
    "validate_split_integrity",
    "check_locked_test_readiness",
]
