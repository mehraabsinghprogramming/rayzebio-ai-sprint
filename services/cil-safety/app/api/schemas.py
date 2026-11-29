"""Request bodies (Pydantic v2). Response shapes are documented in contracts/cil-safety."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_BATCH = 100


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AECodeItem(_Strict):
    verbatim: str = Field(..., min_length=1, max_length=1000)
    ae_seq: str = Field(..., min_length=1, max_length=64)
    usubjid: str = Field(..., min_length=1, max_length=64)
    study_id: str = Field(default="RZ-SIM-001", min_length=1, max_length=64)


class AECodeBatchRequest(_Strict):
    items: list[AECodeItem] = Field(..., min_length=1, max_length=MAX_BATCH)


class LabGradeItem(_Strict):
    analyte: str = Field(..., min_length=1, max_length=32)
    original_value: float
    original_unit: str = Field(..., min_length=1, max_length=32)
    lln: Optional[float] = None
    lln_unit: Optional[str] = Field(default=None, max_length=32)
    usubjid: Optional[str] = Field(default=None, max_length=64)
    lb_seq: Optional[str] = Field(default=None, max_length=64)


class LabGradeBatchRequest(_Strict):
    items: list[LabGradeItem] = Field(..., min_length=1, max_length=MAX_BATCH)


class ConfirmRequest(_Strict):
    reason: Optional[str] = Field(default=None, max_length=500)


class OverrideRequest(_Strict):
    term_id: str = Field(..., min_length=1, max_length=32)
    reason: str = Field(..., min_length=3, max_length=500)

    @field_validator("reason")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("reason must not be blank")
        return v.strip()
