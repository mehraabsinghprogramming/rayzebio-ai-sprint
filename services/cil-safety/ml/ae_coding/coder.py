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
import json
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

from .baseline import RapidFuzzAECoder
from .classifier import DEFAULT_ARTIFACT_DIR, TfidfLogRegAECoder
from .hybrid import DEFAULT_HYBRID_ARTIFACT_DIR, HybridRerankerAECoder
from .interface import AECodingRequest, AECodingResult

BackendType = Literal["hybrid", "tfidf_logreg", "rapidfuzz", "auto"]


def _load_persisted_model(
    artifact_dir: Path,
) -> Union[HybridRerankerAECoder, TfidfLogRegAECoder]:
    """Load a SHA-256-verified persisted AE model safely without pickle."""
    meta_path = artifact_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_type") == "HybridRerankerAECoder":
            return HybridRerankerAECoder.load(artifact_dir)
    return TfidfLogRegAECoder.load(artifact_dir)


class AECoder:
    """
    Production-ready ML-layer facade wrapping the selected persisted AE model.

    Loads the SHA-256-verified JSON+NPZ model artefact once on initialisation
    (never retraining on inference requests and never unpickling untrusted files).
    """

    def __init__(
        self,
        *,
        backend: BackendType = "auto",
        artifact_dir: Optional[Union[str, Path]] = None,
        auto_code_threshold: Optional[float] = None,
    ) -> None:
        if backend == "auto":
            resolved_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_HYBRID_ARTIFACT_DIR
            if not resolved_dir.is_dir():
                resolved_dir = DEFAULT_ARTIFACT_DIR
            engine = _load_persisted_model(resolved_dir)
            if auto_code_threshold is not None:
                engine.auto_code_threshold = float(auto_code_threshold)
            self.backend = "hybrid" if isinstance(engine, HybridRerankerAECoder) else "tfidf_logreg"
            self.artifact_dir = resolved_dir
            self._engine: Union[HybridRerankerAECoder, TfidfLogRegAECoder, RapidFuzzAECoder] = engine
        elif backend == "hybrid":
            resolved_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_HYBRID_ARTIFACT_DIR
            engine = HybridRerankerAECoder.load(resolved_dir)
            if auto_code_threshold is not None:
                engine.auto_code_threshold = float(auto_code_threshold)
            self.backend = "hybrid"
            self.artifact_dir = resolved_dir
            self._engine = engine
        elif backend == "tfidf_logreg":
            resolved_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
            engine = _load_persisted_model(resolved_dir)
            if auto_code_threshold is not None:
                engine.auto_code_threshold = float(auto_code_threshold)
            self.backend = "tfidf_logreg"
            self.artifact_dir = resolved_dir
            self._engine = engine
        elif backend == "rapidfuzz":
            kwargs: dict[str, Any] = {}
            if auto_code_threshold is not None:
                kwargs["auto_code_threshold"] = float(auto_code_threshold)
            self.backend = "rapidfuzz"
            self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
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
        if isinstance(self._engine, (HybridRerankerAECoder, TfidfLogRegAECoder)):
            return {
                "backend": self.backend,
                "model_type": type(self._engine).__name__,
                "model_version": self.model_version,
                "auto_code_threshold": self.auto_code_threshold,
                "temperature": self._engine.temperature_,
                "n_classes": len(self._engine.classes_),
                "artifact_dir": str(self.artifact_dir),
                "training_metadata": dict(self._engine.training_metadata),
            }
        return {
            "backend": self.backend,
            "model_type": type(self._engine).__name__,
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


@lru_cache(maxsize=4)
def get_default_ae_coder(
    backend: BackendType = "auto",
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
