"""
AE Coding sub-package for the RayzeBio CIL Safety ML component.

Day 2: Proposed request/result interface schemas (`interface.py`).
Day 3: RapidFuzz baseline (`baseline.py`), TF-IDF + Logistic Regression
       classifier (`classifier.py`), shared safety/confidence gate (`gate.py`),
       and service facade (`coder.py`).
"""

from .baseline import BASELINE_MODEL_VERSION, RapidFuzzAECoder, ScorerName
from .classifier import DEFAULT_ARTIFACT_DIR, MODEL_VERSION, FeatureMode, TfidfLogRegAECoder
from .coder import AECoder, BackendType, get_default_ae_coder, predict_ae, predict_ae_batch
from .gate import GateDecision, apply_confidence_gate
from .hybrid import (
    DEFAULT_HYBRID_ARTIFACT_DIR,
    EXPERT_NAMES,
    HYBRID_MODEL_VERSION,
    HybridRerankerAECoder,
)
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
    "BASELINE_MODEL_VERSION",
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_HYBRID_ARTIFACT_DIR",
    "DISCLAIMER",
    "EXPERT_NAMES",
    "HYBRID_MODEL_VERSION",
    "MODEL_VERSION",
    "AECoder",
    "AECodingRequest",
    "AECodingResponse",
    "AECodingResult",
    "BackendType",
    "FeatureMode",
    "GateDecision",
    "HybridRerankerAECoder",
    "RapidFuzzAECoder",
    "ReviewStatus",
    "ScorerName",
    "ServiceEnvelope",
    "ServiceMeta",
    "TermCandidate",
    "TfidfLogRegAECoder",
    "ValidationError",
    "ValidationErrorDetail",
    "apply_confidence_gate",
    "get_default_ae_coder",
    "predict_ae",
    "predict_ae_batch",
    "validate_request",
]
