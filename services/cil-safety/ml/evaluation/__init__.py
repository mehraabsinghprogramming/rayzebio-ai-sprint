"""
Evaluation, leakage-prevention, and model validation sub-package for CIL Safety ML.

Day 2: Data split policy, annotation schema (`plan.py`), and annotation template.
Day 3: Reproducible non-leaking AE dev dataset (`ae_dataset.py`) and
       baseline-vs-classifier validation evaluation (`ae_eval.py`).
"""

from .ae_dataset import (
    SAFETY_VALIDATION_CASES,
    VALIDATION_PARAPHRASES,
    AEExampleRecord,
    LeakageReport,
    build_ae_development_dataset,
    verify_train_val_dictionary_leakage,
)
from .ae_eval import (
    BatchAECoderProtocol,
    ModelValidationSummary,
    ThresholdMetrics,
    evaluate_coder_on_validation,
)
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
    "AEExampleRecord",
    "AnnotationRecord",
    "BatchAECoderProtocol",
    "LeakageReport",
    "LeakageViolation",
    "MAX_HUMAN_REVIEW_RATE",
    "MIN_TEST_SET_SIZE",
    "ModelValidationSummary",
    "NEAR_DUPLICATE_THRESHOLD",
    "NearDuplicatePair",
    "ReconciliationEvalCriteria",
    "SAFETY_VALIDATION_CASES",
    "SplitIntegrityReport",
    "SplitType",
    "TARGET_AUTO_CODING_COVERAGE",
    "TARGET_TOP1_ACCURACY",
    "TARGET_TOP3_ACCURACY",
    "TEST_FRACTION",
    "TRAIN_FRACTION",
    "ThresholdMetrics",
    "VAL_FRACTION",
    "VALIDATION_PARAPHRASES",
    "build_ae_development_dataset",
    "check_locked_test_readiness",
    "detect_near_duplicates",
    "evaluate_coder_on_validation",
    "validate_split_integrity",
    "verify_train_val_dictionary_leakage",
]
