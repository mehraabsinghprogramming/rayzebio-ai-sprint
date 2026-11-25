# services/cil-safety/ml/config/__init__.py
"""
Study-level configuration constants and Pydantic v2 settings for the RayzeBio CIL ML sprint.

Usage:
    from ml.config import STUDY_ID, DEFAULT_SEED, N_SUBJECTS, SUBJECTS_PER_ARM, StudyConfig
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Top-level study constants (aligned with ml.data_gen.generator)
# ---------------------------------------------------------------------------
STUDY_ID: str = "RZ-SIM-001"
DEFAULT_SEED: int = 42
N_SUBJECTS: int = 120
SUBJECTS_PER_ARM: int = 60  # 2 arms: investigational + Standard of Care

SITES: dict[str, str] = {
    "SITE01": "UK",
    "SITE02": "USA",
    "SITE03": "Germany",
    "SITE04": "Australia",
}

INVESTIGATIONAL_ARM: str = "Ac-225 Investigational"
CONTROL_ARM: str = "Standard of Care"

# Provisional confidence thresholds — PROVISIONAL PENDING APPROVAL
AUTO_CODE_THRESHOLD: float = 0.80
REVIEW_THRESHOLD: float = 0.60


class StudyConfig(BaseModel):
    """Pydantic v2 configuration model for synthetic study RZ-SIM-001 and ML thresholds."""

    study_id: str = Field(default=STUDY_ID, description="Synthetic study identifier.")
    seed: int = Field(default=DEFAULT_SEED, description="Deterministic RNG seed.")
    n_subjects: int = Field(default=N_SUBJECTS, ge=1, description="Total fictional subjects.")
    subjects_per_arm: int = Field(
        default=SUBJECTS_PER_ARM,
        ge=1,
        description="Fictional subjects per treatment arm.",
    )
    n_arms: int = Field(default=2, ge=1, description="Number of study arms.")
    sites: dict[str, str] = Field(
        default_factory=lambda: dict(SITES),
        description="Mapping of site ID to country.",
    )
    site_ids: list[str] = Field(
        default_factory=lambda: list(SITES.keys()),
        description="Ordered list of participating site identifiers.",
    )
    investigational_arm: str = Field(
        default=INVESTIGATIONAL_ARM,
        description="Investigational arm label.",
    )
    control_arm: str = Field(
        default=CONTROL_ARM,
        description="Control arm label.",
    )
    auto_code_threshold: float = Field(
        default=AUTO_CODE_THRESHOLD,
        ge=0.0,
        le=1.0,
        description=(
            "PROVISIONAL PENDING APPROVAL: top-1 confidence >= threshold routes to AUTO_CODED."
        ),
    )
    review_threshold: float = Field(
        default=REVIEW_THRESHOLD,
        ge=0.0,
        le=1.0,
        description=(
            "PROVISIONAL PENDING APPROVAL: confidence < threshold routes to REVIEW_REQUIRED."
        ),
    )

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "StudyConfig":
        if self.review_threshold > self.auto_code_threshold:
            raise ValueError(
                f"review_threshold ({self.review_threshold}) must not exceed "
                f"auto_code_threshold ({self.auto_code_threshold})"
            )
        return self


__all__ = [
    "STUDY_ID",
    "DEFAULT_SEED",
    "N_SUBJECTS",
    "SUBJECTS_PER_ARM",
    "SITES",
    "INVESTIGATIONAL_ARM",
    "CONTROL_ARM",
    "AUTO_CODE_THRESHOLD",
    "REVIEW_THRESHOLD",
    "StudyConfig",
]
