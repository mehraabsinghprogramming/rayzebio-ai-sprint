"""
AE Coding sub-package for the RayzeBio CIL Safety ML component.

Day 2: Proposed request/result interface schemas (`interface.py`).
Day 3: Fuzzy, TF-IDF, and ensemble AE coding engine implementation.
"""

from .interface import (
    DISCLAIMER,
    AECodingRequest,
    AECodingResponse,
    AECodingResult,
    ReviewStatus,
    ServiceEnvelope,
    ServiceMeta,
    TermCandidate,
    ValidationError,
    ValidationErrorDetail,
    validate_request,
)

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
