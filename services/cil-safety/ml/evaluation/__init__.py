"""
Evaluation, leakage-prevention, and model validation sub-package for CIL Safety ML.

Day 2: Data split policy, annotation schema (`plan.py`), and annotation template.
Day 3: Reproducible non-leaking AE dev dataset (`ae_dataset.py`) and
       baseline-vs-classifier validation evaluation (`ae_eval.py`).
"""

from .ae_dataset import (
    SAFETY_VALIDATION_CASES,
    VALIDATION_HOLDOUT_V2_PARAPHRASES,
    VALIDATION_PARAPHRASES,
    AEExampleRecord,
    LeakageReport,
    build_ae_development_dataset,
    build_ae_holdout_v2_dataset,
    verify_split_separation,
    verify_train_val_dictionary_leakage,
)
from .ae_eval import (
    BatchAECoderProtocol,
    ModelValidationSummary,
    ThresholdMetrics,
    evaluate_coder_on_validation,
)
from .reconciliation_eval import (
    ReconciliationScoreReport,
    extract_synthetic_reconciliation_gold,
    load_reconciliation_scenarios,
    prepare_ml_inputs_for_scenario,
    score_reconciliation_predictions,
)
from .run_locked_test_eval import (
    compute_cohens_kappa,
    load_human_annotations_csv,
    prepare_blinded_annotation_workbook,
    run_locked_test_evaluation,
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
    "ReconciliationScoreReport",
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
    "VALIDATION_HOLDOUT_V2_PARAPHRASES",
    "VALIDATION_PARAPHRASES",
    "build_ae_development_dataset",
    "build_ae_holdout_v2_dataset",
    "check_locked_test_readiness",
    "compute_cohens_kappa",
    "detect_near_duplicates",
    "evaluate_coder_on_validation",
    "extract_synthetic_reconciliation_gold",
    "load_human_annotations_csv",
    "load_reconciliation_scenarios",
    "prepare_blinded_annotation_workbook",
    "prepare_ml_inputs_for_scenario",
    "run_locked_test_evaluation",
    "score_reconciliation_predictions",
    "validate_split_integrity",
    "verify_split_separation",
    "verify_train_val_dictionary_leakage",
]
