"""
Laboratory normalisation and CTCAE grading sub-package.

Day 2: Analyte enums, CTCAE grade definitions, and unit/threshold specs (`interface.py`).
Day 3: Deterministic unit conversion and CTCAE toxicity grading engine (Mehraab),
       supplying normalised/graded lab outputs consumed by Tanmay's reconciliation service.
"""

from .interface import (
    CANONICAL_UNITS,
    CREATININE_CANONICAL_UNIT,
    CREATININE_PENDING_NOTE,
    CREATININE_THRESHOLDS,
    DOCUMENTED_LAB_UNITS,
    HAEMOGLOBIN_CANONICAL_UNIT,
    HAEMOGLOBIN_THRESHOLDS,
    LYMPHOCYTES_CANONICAL_UNIT,
    LYMPHOCYTES_THRESHOLDS,
    NEUTROPHILS_CANONICAL_UNIT,
    NEUTROPHILS_THRESHOLDS,
    PLATELETS_CANONICAL_UNIT,
    PLATELETS_THRESHOLDS,
    UNIT_CONVERSION_FACTORS,
    AnalyteType,
    CTCAEGrade,
    LabGradeResult,
    LabGradingRequest,
    LabNormalisationRequest,
    LabNormalisationResult,
    LabValidationError,
    validate_lab_request,
)

__all__ = [
    "CTCAEGrade",
    "AnalyteType",
    "DOCUMENTED_LAB_UNITS",
    "UNIT_CONVERSION_FACTORS",
    "PLATELETS_THRESHOLDS",
    "PLATELETS_CANONICAL_UNIT",
    "NEUTROPHILS_THRESHOLDS",
    "NEUTROPHILS_CANONICAL_UNIT",
    "LYMPHOCYTES_THRESHOLDS",
    "LYMPHOCYTES_CANONICAL_UNIT",
    "HAEMOGLOBIN_THRESHOLDS",
    "HAEMOGLOBIN_CANONICAL_UNIT",
    "CREATININE_THRESHOLDS",
    "CREATININE_PENDING_NOTE",
    "CREATININE_CANONICAL_UNIT",
    "CANONICAL_UNITS",
    "LabNormalisationRequest",
    "LabNormalisationResult",
    "LabGradingRequest",
    "LabGradeResult",
    "LabValidationError",
    "validate_lab_request",
]
