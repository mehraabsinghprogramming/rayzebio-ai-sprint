"""
AE Coding Interface — Proposed ML-to-Service Contract.
Author: Mehraab Singh (ML Owner)

IMPORTANT: This module defines the PROPOSED interface that the ML layer will
expose to Tanmay's FastAPI service. These are NOT finalized API contracts.
Coordinate with Tanmay before freezing any schemas.

The service layer is responsible for:
- HTTP handling and response envelope
- Authentication and RBAC
- Database persistence
- Audit logging

The ML layer is responsible for:
- Text preprocessing
- Term candidate generation
- Confidence scoring
- Human-review flagging
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError as PydanticValidationError,
    field_validator,
)

DISCLAIMER = (
    "PROPOSED INTERFACE ONLY — Not a trained model. "
    "Fixtures are synthetic examples for integration testing only."
)


class ReviewStatus(str, Enum):
    AUTO_CODED = "AUTO_CODED"            # confidence >= threshold, no review needed
    REVIEW_REQUIRED = "REVIEW_REQUIRED"  # confidence < threshold
    AMBIGUOUS = "AMBIGUOUS"              # ambiguous verbatim (e.g. N/V)
    CONFLICT = "CONFLICT"                # conflicting candidates
    PENDING = "PENDING"                  # awaiting processing


class TermCandidate(BaseModel):
    """Single candidate clinical term returned by the AE coding engine."""

    model_config = ConfigDict(str_strip_whitespace=False)

    term_id: str = Field(..., min_length=1, description="Internal CIL-* term identifier.")
    preferred_term: str = Field(..., min_length=1, description="Preferred clinical term label.")
    soc: str = Field(..., min_length=1, description="System Organ Class label.")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score in [0.0, 1.0].")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence in [0.0, 1.0].")
    match_method: str = Field(
        ...,
        min_length=1,
        description='Matching method used ("exact", "fuzzy", "tfidf", "semantic", etc.).',
    )

    @field_validator("term_id", "preferred_term", "soc", "match_method")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace-only")
        return value


class AECodingRequest(BaseModel):
    """Input payload for coding one adverse event verbatim."""

    model_config = ConfigDict(str_strip_whitespace=False)

    verbatim: str = Field(..., min_length=1, max_length=1000, description="Raw AE verbatim string.")
    ae_seq: str = Field(..., min_length=1, description="Adverse event sequence identifier.")
    usubjid: str = Field(..., min_length=1, description="Unique subject identifier.")
    study_id: str = Field(default="RZ-SIM-001", min_length=1, description="Study identifier.")

    @field_validator("verbatim", "ae_seq", "usubjid", "study_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace-only")
        return value


class ServiceMeta(BaseModel):
    """Metadata attached to every service response envelope."""

    request_id: str = Field(..., min_length=1)
    model_version: str = Field(..., min_length=1)
    latency_ms: float = Field(..., ge=0.0)


class ServiceEnvelope(BaseModel):
    """Official FastAPI service response envelope wrapping ML outputs."""

    success: bool
    data: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    meta: ServiceMeta


class AECodingResult(BaseModel):
    """
    ML layer output for one AE coding request.

    The service layer wraps this in the official response envelope::

        {
            "success": true,
            "data": <this object as dict>,
            "error": null,
            "meta": {"request_id": "...", "model_version": "...", "latency_ms": 0}
        }
    """

    ae_seq: str = Field(..., min_length=1)
    usubjid: str = Field(..., min_length=1)
    verbatim: str = Field(..., min_length=1)
    verbatim_normalized: str = Field(..., min_length=1, description="Preprocessed verbatim.")
    top_candidates: list[TermCandidate] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 ranked candidate clinical terms.",
    )
    top_1_term_id: Optional[str] = Field(
        default=None,
        description="Best candidate term_id, or None if no confident/unambiguous match.",
    )
    top_1_confidence: float = Field(..., ge=0.0, le=1.0)
    review_status: ReviewStatus
    review_reason: Optional[str] = Field(
        default=None,
        description="Human-readable rationale when review or note is triggered.",
    )
    is_ambiguous: bool = Field(..., description="True for compound/ambiguous verbatims such as N/V.")
    model_version: str = Field(default="CIL-ML-v0.1-PROPOSED", min_length=1)
    processed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC ISO-8601 processing timestamp.",
    )
    disclaimer: str = Field(default=DISCLAIMER)

    def to_dict(self) -> dict[str, Any]:
        """Serialise result to a plain JSON-safe dictionary via Pydantic v2."""
        return self.model_dump(mode="json")

    @classmethod
    def wrap_in_envelope(
        cls,
        result: "AECodingResult",
        request_id: str,
        latency_ms: float,
    ) -> dict[str, Any]:
        """Wrap ML result in the validated official service response envelope."""
        envelope = ServiceEnvelope(
            success=True,
            data=result.to_dict(),
            error=None,
            meta=ServiceMeta(
                request_id=request_id,
                model_version=result.model_version,
                latency_ms=latency_ms,
            ),
        )
        return envelope.model_dump(mode="json")


class ValidationErrorDetail(BaseModel):
    """Structured field validation error returned before model inference."""

    field: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    code: str = Field(..., min_length=1)


# Backwards-compatible alias for callers importing ValidationError from this module.
ValidationError = ValidationErrorDetail


class AECodingResponse(BaseModel):
    """Full response including potential validation errors."""

    result: Optional[AECodingResult] = None
    errors: list[ValidationErrorDetail] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------

_FIELD_ERROR_CODES = {
    "verbatim": "VERBATIM_INVALID",
    "ae_seq": "AE_SEQ_EMPTY",
    "usubjid": "USUBJID_EMPTY",
    "study_id": "STUDY_ID_EMPTY",
}


def validate_request(request: AECodingRequest | dict[str, Any]) -> list[ValidationErrorDetail]:
    """
    Validate an :class:`AECodingRequest` (or raw dict) and return structured errors.

    Supports both Pydantic validation errors (when passed a dict or unvalidated
    ``model_construct`` instance) and explicit field checks.
    Returns an empty list when the request is valid.
    """
    errors: list[ValidationErrorDetail] = []

    if isinstance(request, dict):
        try:
            AECodingRequest.model_validate(request)
            return []
        except PydanticValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ())) or "request"
                err_type = err.get("type", "")
                if loc == "verbatim" and err_type == "string_too_long":
                    code = "VERBATIM_TOO_LONG"
                elif loc == "verbatim":
                    code = "VERBATIM_EMPTY"
                else:
                    code = _FIELD_ERROR_CODES.get(loc, "VALIDATION_ERROR")
                errors.append(
                    ValidationErrorDetail(
                        field=loc,
                        message=err.get("msg", "Invalid value"),
                        code=code,
                    )
                )
            return errors

    # Explicit checks (also handles model_construct() instances in tests)
    if not isinstance(request.verbatim, str) or not request.verbatim.strip():
        errors.append(
            ValidationErrorDetail(
                field="verbatim",
                message="verbatim must be a non-empty string",
                code="VERBATIM_EMPTY",
            )
        )
    elif len(request.verbatim) > 1000:
        errors.append(
            ValidationErrorDetail(
                field="verbatim",
                message="verbatim exceeds maximum length of 1000 characters",
                code="VERBATIM_TOO_LONG",
            )
        )

    if not isinstance(request.ae_seq, str) or not request.ae_seq.strip():
        errors.append(
            ValidationErrorDetail(
                field="ae_seq",
                message="ae_seq must be a non-empty string",
                code="AE_SEQ_EMPTY",
            )
        )

    if not isinstance(request.usubjid, str) or not request.usubjid.strip():
        errors.append(
            ValidationErrorDetail(
                field="usubjid",
                message="usubjid must be a non-empty string",
                code="USUBJID_EMPTY",
            )
        )

    if not isinstance(request.study_id, str) or not request.study_id.strip():
        errors.append(
            ValidationErrorDetail(
                field="study_id",
                message="study_id must be a non-empty string",
                code="STUDY_ID_EMPTY",
            )
        )

    return errors


__all__ = [
    "DISCLAIMER",
    "ReviewStatus",
    "TermCandidate",
    "AECodingRequest",
    "ServiceMeta",
    "ServiceEnvelope",
    "AECodingResult",
    "ValidationErrorDetail",
    "ValidationError",
    "AECodingResponse",
    "validate_request",
]
