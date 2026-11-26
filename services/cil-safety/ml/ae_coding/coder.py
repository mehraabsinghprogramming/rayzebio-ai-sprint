"""
High-level AE coding facade for FastAPI service and offline batch integration.
Author: Mehraab Singh (ML Owner)

Usage by Tanmay's FastAPI service (local Python import, no HTTP hop):
    from ml.ae_coding.coder import AECoder

    coder = AECoder()  # Loads verified persisted model artifact safely (no pickle)
    result = coder.code(request)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

from .baseline import RapidFuzzAECoder
from .classifier import DEFAULT_ARTIFACT_DIR, TfidfLogRegAECoder
from .interface import AECodingRequest, AECodingResult


class AECoder:
    """
    Production-ready ML-layer facade wrapping the selected persisted AE model.

    Loads the SHA-256-verified JSON+NPZ model artefact once on initialisation
    (never retraining on inference requests and never unpickling untrusted files).
    """

    def __init__(
        self,
        *,
        backend: Literal["tfidf_logreg", "rapidfuzz"] = "tfidf_logreg",
        artifact_dir: Union[str, Path] = DEFAULT_ARTIFACT_DIR,
        auto_code_threshold: Optional[float] = None,
    ) -> None:
        self.backend = backend
        self.artifact_dir = Path(artifact_dir)

        if backend == "tfidf_logreg":
            engine = TfidfLogRegAECoder.load(self.artifact_dir)
            if auto_code_threshold is not None:
                engine.auto_code_threshold = float(auto_code_threshold)
            self._engine: Union[TfidfLogRegAECoder, RapidFuzzAECoder] = engine
        elif backend == "rapidfuzz":
            kwargs: dict[str, Any] = {}
            if auto_code_threshold is not None:
                kwargs["auto_code_threshold"] = float(auto_code_threshold)
            self._engine = RapidFuzzAECoder(**kwargs)
        else:
            raise ValueError(f"Unsupported AE coder backend: {backend!r}")

    @property
    def model_version(self) -> str:
        return self._engine.model_version

    @property
    def auto_code_threshold(self) -> float:
        return self._engine.auto_code_threshold

    def get_model_metadata(self) -> dict[str, Any]:
        """Return safe inspection metadata for health-check / audit reporting."""
        if isinstance(self._engine, TfidfLogRegAECoder):
            return {
                "backend": self.backend,
                "model_version": self.model_version,
                "auto_code_threshold": self.auto_code_threshold,
                "temperature": self._engine.temperature_,
                "n_classes": len(self._engine.classes_),
                "artifact_dir": str(self.artifact_dir),
                "training_metadata": dict(self._engine.training_metadata),
            }
        return {
            "backend": self.backend,
            "model_version": self.model_version,
            "auto_code_threshold": self.auto_code_threshold,
            "scorer": self._engine.scorer,
            "n_dictionary_terms": len(self._engine.dictionary),
        }

    def code(self, request: Union[AECodingRequest, dict[str, Any]]) -> AECodingResult:
        """Code one adverse event verbatim with top-3 candidates and confidence gating."""
        return self._engine.code(request)

    def code_batch(
        self,
        requests: Sequence[Union[AECodingRequest, dict[str, Any]]],
    ) -> list[AECodingResult]:
        """Deterministically code a batch of AE requests."""
        return self._engine.code_batch(requests)


@lru_cache(maxsize=2)
def get_default_ae_coder(
    backend: Literal["tfidf_logreg", "rapidfuzz"] = "tfidf_logreg",
) -> AECoder:
    """Return a cached :class:`AECoder` instance so the model is loaded once per process."""
    return AECoder(backend=backend)


def predict_ae(request: Union[AECodingRequest, dict[str, Any]]) -> AECodingResult:
    """Convenience single-record inference helper backed by the cached default model."""
    return get_default_ae_coder().code(request)


def predict_ae_batch(
    requests: Sequence[Union[AECodingRequest, dict[str, Any]]],
) -> list[AECodingResult]:
    """Convenience batch inference helper backed by the cached default model."""
    return get_default_ae_coder().code_batch(requests)


__all__ = [
    "AECoder",
    "get_default_ae_coder",
    "predict_ae",
    "predict_ae_batch",
]
