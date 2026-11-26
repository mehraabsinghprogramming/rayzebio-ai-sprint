"""
Laboratory Normalisation and Grading Interface.
Author: Mehraab Singh (ML Owner)

PENDING: Creatinine grading thresholds not supplied.
         Marked as PENDING — awaiting clarification from lead developer.
         See docs/clarifications.md, Question 1.

Supported units across analytes:
- Cell counts (Platelets, Neutrophils, Lymphocytes):
    - Canonical unit: ``10^9/L``
    - Supported alternate units: ``10^3/µL`` (factor 1.0), ``/µL`` (factor 0.001)
- Haemoglobin:
    - Canonical unit: ``g/dL``
    - Supported alternate unit: ``g/L`` (factor 0.1)
- Creatinine (grading PENDING clarification):
    - Observed / documented units: ``µmol/L``, ``mg/dL`` (canonical unit pending)

Failure / edge-case flags:
- Unsupported unit -> ``unit_supported=False``, ``grade=CTCAEGrade.UNKNOWN`` (-1)
- Contradictory or missing LLN (e.g. LLN <= 0 or LLN below Grade 2 cutoff)
  -> ``contradictory_lln=True``, ``grade=CTCAEGrade.UNKNOWN`` (-1)

NOTE: Actual grading engine implementation is Day 3.
      This module defines Pydantic v2 schemas, supported unit specifications,
      and CTCAE threshold constants only.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Optional, Union

from pydantic import (
    BaseModel,
    Field,
    ValidationError as PydanticValidationError,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class CTCAEGrade(int, Enum):
    NORMAL = 0      # Proposed Grade 0 convention — pending confirmation
    GRADE_1 = 1
    GRADE_2 = 2
    GRADE_3 = 3
    GRADE_4 = 4
    UNKNOWN = -1    # Cannot grade (unsupported unit, missing/contradictory LLN, etc.)
    PENDING = -2    # Grading rules not yet implemented (e.g., creatinine)


class GradingStatus(str, Enum):
    GRADED = "GRADED"
    PENDING_CLARIFICATION = "PENDING_CLARIFICATION"
    UNSUPPORTED_UNIT = "UNSUPPORTED_UNIT"
    CONTRADICTORY_LLN = "CONTRADICTORY_LLN"
    INVALID_INPUT = "INVALID_INPUT"


class AnalyteType(str, Enum):
    PLATELETS = "PLATELETS"
    NEUTROPHILS = "NEUTROPHILS"
    LYMPHOCYTES = "LYMPHOCYTES"
    HAEMOGLOBIN = "HAEMOGLOBIN"
    CREATININE = "CREATININE"


# ---------------------------------------------------------------------------
# Supported Units & Conversion Factors to Canonical Units
# ---------------------------------------------------------------------------

DOCUMENTED_LAB_UNITS: tuple[str, ...] = (
    "10^9/L",
    "10^3/µL",
    "/µL",
    "g/dL",
    "g/L",
    "µmol/L",
)

UNIT_CONVERSION_FACTORS: dict[AnalyteType, dict[str, Optional[float]]] = {
    AnalyteType.PLATELETS: {
        "10^9/L": 1.0,
        "10^3/µL": 1.0,
        "/µL": 0.001,
    },
    AnalyteType.NEUTROPHILS: {
        "10^9/L": 1.0,
        "10^3/µL": 1.0,
        "/µL": 0.001,
    },
    AnalyteType.LYMPHOCYTES: {
        "10^9/L": 1.0,
        "10^3/µL": 1.0,
        "/µL": 0.001,
    },
    AnalyteType.HAEMOGLOBIN: {
        "g/dL": 1.0,
        "g/L": 0.1,
    },
    AnalyteType.CREATININE: {
        "µmol/L": None,  # Canonical unit pending clarification (docs/clarifications.md Q1)
        "mg/dL": None,
    },
}


# ---------------------------------------------------------------------------
# CTCAE v5 Grading Thresholds (Section 13)
# Boundaries are expressed in canonical units per analyte.
#
# Convention: grade applies when normalised value < threshold.
# Grade 0 (NORMAL) = provisional convention for within normal limits (value >= LLN).
# ---------------------------------------------------------------------------

# Platelets (10^9/L) — absolute thresholds
# Grade 1: < LLN to 75.0 × 10^9/L
# Grade 2: < 75.0 to 50.0 × 10^9/L
# Grade 3: < 50.0 to 25.0 × 10^9/L
# Grade 4: < 25.0 × 10^9/L
PLATELETS_THRESHOLDS: dict[str, float] = {
    "GRADE_4": 25.0,    # 25.0 × 10^9/L
    "GRADE_3": 50.0,    # 50.0 × 10^9/L
    "GRADE_2": 75.0,    # 75.0 × 10^9/L
    # Grade 1: < LLN (use subject LLN from lab reference range)
}
PLATELETS_CANONICAL_UNIT = "10^9/L"

# Neutrophils (ANC, 10^9/L) — absolute thresholds
# Grade 1: < LLN to 1.5 × 10^9/L
# Grade 2: < 1.5 to 1.0 × 10^9/L
# Grade 3: < 1.0 to 0.5 × 10^9/L
# Grade 4: < 0.5 × 10^9/L
NEUTROPHILS_THRESHOLDS: dict[str, float] = {
    "GRADE_4": 0.5,
    "GRADE_3": 1.0,
    "GRADE_2": 1.5,
    # Grade 1: < LLN
}
NEUTROPHILS_CANONICAL_UNIT = "10^9/L"

# Lymphocytes (10^9/L) — absolute thresholds
# Grade 1: < LLN to 0.8 × 10^9/L
# Grade 2: < 0.8 to 0.5 × 10^9/L
# Grade 3: < 0.5 to 0.2 × 10^9/L
# Grade 4: < 0.2 × 10^9/L
LYMPHOCYTES_THRESHOLDS: dict[str, float] = {
    "GRADE_4": 0.2,
    "GRADE_3": 0.5,
    "GRADE_2": 0.8,
    # Grade 1: < LLN
}
LYMPHOCYTES_CANONICAL_UNIT = "10^9/L"

# Haemoglobin (g/dL) — absolute thresholds
# Grade 1: < LLN to 10.0 g/dL
# Grade 2: < 10.0 to 8.0 g/dL
# Grade 3: < 8.0 g/dL
# Grade 4: None — explicitly NOT graded in this sprint (clinical judgement required)
HAEMOGLOBIN_THRESHOLDS: dict[str, Optional[float]] = {
    "GRADE_4": None,   # Explicitly not graded in this sprint (life-threatening clinical criteria)
    "GRADE_3": 8.0,    # g/dL
    "GRADE_2": 10.0,   # g/dL
    # Grade 1: < LLN
}
HAEMOGLOBIN_CANONICAL_UNIT = "g/dL"

# Creatinine — PENDING CLARIFICATION
# CTCAE v5 uses fold-over-baseline or ULN, but exact cutoffs and required
# units (mg/dL vs µmol/L) have NOT been confirmed by the lead developer.
# See docs/clarifications.md, Question 1.
CREATININE_THRESHOLDS: dict[str, Optional[float]] = {}  # intentionally empty until clarification
CREATININE_PENDING_NOTE = (
    "Creatinine CTCAE grading thresholds are PENDING clarification. "
    "CTCAE v5 tables require confirmation of: (a) baseline creatinine value, "
    "(b) whether to use fold-over-baseline or absolute ULN cutoffs, "
    "(c) canonical unit (mg/dL vs µmol/L). "
    "See docs/clarifications.md Q1."
)
CREATININE_CANONICAL_UNIT = "PENDING"  # mg/dL or µmol/L — not yet confirmed

CANONICAL_UNITS: dict[AnalyteType, str] = {
    AnalyteType.PLATELETS: PLATELETS_CANONICAL_UNIT,
    AnalyteType.NEUTROPHILS: NEUTROPHILS_CANONICAL_UNIT,
    AnalyteType.LYMPHOCYTES: LYMPHOCYTES_CANONICAL_UNIT,
    AnalyteType.HAEMOGLOBIN: HAEMOGLOBIN_CANONICAL_UNIT,
    AnalyteType.CREATININE: CREATININE_CANONICAL_UNIT,
}


# ---------------------------------------------------------------------------
# Pydantic v2 Request / Result Models
# ---------------------------------------------------------------------------

class LabNormalisationRequest(BaseModel):
    """Request to normalise a laboratory measurement to the analyte's canonical unit."""

    analyte: AnalyteType
    original_value: float = Field(..., ge=0.0, description="Reported numeric lab value.")
    original_unit: str = Field(..., min_length=1, description="Reported measurement unit.")
    original_lln: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional reported lower limit of normal in original_unit.",
    )

    @field_validator("original_value", mode="before")
    @classmethod
    def _reject_bool_value(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("original_value must be numeric, not bool")
        return value

    @field_validator("original_lln", mode="before")
    @classmethod
    def _reject_bool_lln(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("original_lln must be numeric, not bool")
        return value

    @field_validator("original_value")
    @classmethod
    def _finite_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("original_value must be finite")
        return value

    @field_validator("original_unit")
    @classmethod
    def _unit_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("original_unit must not be empty or whitespace-only")
        return value

    @field_validator("original_lln")
    @classmethod
    def _finite_lln(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("original_lln must be finite")
        return value


class LabNormalisationResult(BaseModel):
    """Output of unit normalisation for one laboratory measurement."""

    analyte: Optional[AnalyteType] = None
    original_value: float
    original_unit: str = Field(..., min_length=1)
    normalised_value: Optional[float] = None  # None if unit not convertible or pending
    normalised_unit: str = Field(..., min_length=1)
    conversion_applied: bool
    conversion_factor: Optional[float] = None
    normalisation_note: str
    unit_supported: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialise result to a plain JSON-safe dictionary."""
        return self.model_dump(mode="json")


class LabGradingRequest(BaseModel):
    """Request to normalise (if needed) and CTCAE-grade one laboratory result."""

    analyte: AnalyteType
    original_value: float = Field(..., ge=0.0, description="Reported numeric lab value.")
    original_unit: str = Field(..., min_length=1, description="Reported measurement unit.")
    lln: Optional[float] = Field(
        default=None,
        description="Lower limit of normal (in original_unit unless lln_unit is provided).",
    )
    lln_unit: Optional[str] = Field(
        default=None,
        description="Optional unit for lln; defaults to original_unit when omitted.",
    )
    usubjid: Optional[str] = Field(default=None, description="Optional subject identifier.")
    lb_seq: Optional[str] = Field(default=None, description="Optional lab sequence ID.")

    @field_validator("original_value", mode="before")
    @classmethod
    def _reject_bool_value(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("original_value must be numeric, not bool")
        return value

    @field_validator("lln", mode="before")
    @classmethod
    def _reject_bool_lln(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("lln must be numeric, not bool")
        return value

    @field_validator("original_value")
    @classmethod
    def _finite_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("original_value must be finite")
        return value

    @field_validator("original_unit")
    @classmethod
    def _unit_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("original_unit must not be empty or whitespace-only")
        return value

    @field_validator("lln")
    @classmethod
    def _finite_lln(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("lln must be finite")
        return value


class LabGradeResult(BaseModel):
    """Output of laboratory normalisation and CTCAE grading."""

    analyte: AnalyteType
    original_value: Optional[float] = None
    original_unit: Optional[str] = None
    original_lln: Optional[float] = None
    lln_unit: Optional[str] = None
    value_norm: Optional[float] = None     # None when unit_supported=False
    unit_norm: str = Field(..., min_length=1)
    lln: Optional[float] = None            # Normalised LLN in canonical unit
    grade: CTCAEGrade
    grade_label: Optional[str] = None      # Derived automatically from grade if omitted
    grading_status: Optional[GradingStatus] = None
    grade_rationale: str = Field(..., min_length=1)
    contradictory_lln: bool = False        # True if LLN is missing, <=0, or inconsistent with thresholds
    unit_supported: bool = True            # False if unit cannot be converted
    pending_clarification: bool = False    # True for creatinine
    requires_clinical_review: Optional[bool] = None
    rule_version: str = Field(default="CIL-CTCAE-SPRINT-v0.3-DEMO", min_length=1)
    disclaimer: str = "CTCAE grading thresholds used are for demonstration only."

    @model_validator(mode="after")
    def _populate_grade_label(self) -> "LabGradeResult":
        if self.grade_label is None:
            self.grade_label = self.grade.name
        if self.grading_status is None:
            if self.pending_clarification or self.grade == CTCAEGrade.PENDING:
                self.grading_status = GradingStatus.PENDING_CLARIFICATION
            elif not self.unit_supported:
                self.grading_status = GradingStatus.UNSUPPORTED_UNIT
            elif self.contradictory_lln:
                self.grading_status = GradingStatus.CONTRADICTORY_LLN
            elif self.grade == CTCAEGrade.UNKNOWN:
                self.grading_status = GradingStatus.INVALID_INPUT
            else:
                self.grading_status = GradingStatus.GRADED
        if self.requires_clinical_review is None:
            self.requires_clinical_review = bool(
                self.pending_clarification
                or not self.unit_supported
                or self.contradictory_lln
                or self.grade in (CTCAEGrade.GRADE_3, CTCAEGrade.GRADE_4, CTCAEGrade.UNKNOWN, CTCAEGrade.PENDING)
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialise result to a plain JSON-safe dictionary."""
        return self.model_dump(mode="json")


class LabReconciliationRecord(BaseModel):
    """
    Stable ML-to-Reconciliation record consumed by Tanmay's reconciliation engine.

    Preserves partial dates verbatim without inventing missing calendar days and
    explicitly surfaces unsupported/unresolved lab cases.
    """

    lb_seq: str = Field(..., min_length=1)
    usubjid: str = Field(..., min_length=1)
    analyte: Union[AnalyteType, str]
    lbdtc: str = Field(..., description="Collection date string preserved verbatim as provided.")
    is_partial_date: bool
    original_value: Optional[float] = None
    original_unit: str = Field(..., min_length=1)
    value_norm: Optional[float] = None
    unit_norm: str = Field(..., min_length=1)
    lln_norm: Optional[float] = None
    grade: CTCAEGrade
    grade_label: str = Field(..., min_length=1)
    grading_status: GradingStatus
    matching_term_id: Optional[str] = None
    matching_preferred_term: Optional[str] = None
    eligible_for_reconciliation: bool
    is_unresolved: bool
    unresolved_reason: Optional[str] = None
    rule_version: str = Field(..., min_length=1)

    def to_dict(self) -> dict[str, Any]:
        """Serialise reconciliation-ready record to a JSON-safe dictionary."""
        return self.model_dump(mode="json")


class LabValidationError(BaseModel):
    """Structured validation error for malformed lab requests."""

    field: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    code: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------

def validate_lab_request(
    request: LabNormalisationRequest | LabGradingRequest | dict[str, Any],
) -> list[LabValidationError]:
    """
    Validate a :class:`LabNormalisationRequest`, :class:`LabGradingRequest`, or dict.

    Returns an empty list when valid, or structured :class:`LabValidationError` items.
    Note: unsupported measurement units (e.g. ``"mg/dL"`` for Platelets) and
    contradictory LLN values are valid request shapes that grade to
    ``CTCAEGrade.UNKNOWN`` (``unit_supported=False`` / ``contradictory_lln=True``);
    this validator checks structural/numerical validity of the request itself.
    """
    errors: list[LabValidationError] = []

    if isinstance(request, dict):
        model_cls = LabGradingRequest if "lln" in request else LabNormalisationRequest
        try:
            model_cls.model_validate(request)
        except PydanticValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ())) or "request"
                errors.append(
                    LabValidationError(
                        field=loc,
                        message=err.get("msg", "Invalid lab request field"),
                        code=f"LAB_{loc.upper()}_INVALID",
                    )
                )
            return errors
        parsed = model_cls.model_validate(request)
        return validate_lab_request(parsed)

    # Explicit checks (also handles model_construct() instances)
    if not isinstance(request.analyte, AnalyteType):
        try:
            AnalyteType(request.analyte)
        except ValueError:
            errors.append(
                LabValidationError(
                    field="analyte",
                    message=f"Unsupported analyte: {request.analyte!r}",
                    code="LAB_ANALYTE_INVALID",
                )
            )

    if (
        not isinstance(request.original_value, (int, float))
        or isinstance(request.original_value, bool)
        or not math.isfinite(request.original_value)
        or request.original_value < 0.0
    ):
        errors.append(
            LabValidationError(
                field="original_value",
                message="original_value must be a finite number >= 0",
                code="LAB_VALUE_INVALID",
            )
        )

    if not isinstance(request.original_unit, str) or not request.original_unit.strip():
        errors.append(
            LabValidationError(
                field="original_unit",
                message="original_unit must be a non-empty string",
                code="LAB_UNIT_EMPTY",
            )
        )

    lln_value = getattr(request, "lln", getattr(request, "original_lln", None))
    if lln_value is not None:
        if (
            not isinstance(lln_value, (int, float))
            or isinstance(lln_value, bool)
            or not math.isfinite(lln_value)
            or lln_value <= 0.0
        ):
            errors.append(
                LabValidationError(
                    field="lln",
                    message="lln must be a finite number > 0 when provided",
                    code="LAB_LLN_INVALID",
                )
            )

    return errors


__all__ = [
    "CTCAEGrade",
    "GradingStatus",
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
    "LabReconciliationRecord",
    "LabValidationError",
    "validate_lab_request",
]
