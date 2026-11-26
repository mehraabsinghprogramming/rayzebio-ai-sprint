"""
Deterministic clinical laboratory unit normalisation engine.
Author: Mehraab Singh (ML Owner)

Converts explicitly recognised ASCII and Unicode laboratory measurement units
into each analyte's canonical unit using exact decimal arithmetic:

- Platelets / Neutrophils / Lymphocytes -> ``10^9/L``
    - ``10^9/L`` (factor ``1``)
    - ``10^3/µL`` and explicit ASCII/Unicode equivalents (factor ``1``)
    - ``/µL`` and explicit ASCII/Unicode equivalents (factor ``0.001``, divide by 1,000)
- Haemoglobin -> ``g/dL``
    - ``g/dL`` and explicit variants (factor ``1``)
    - ``g/L`` and explicit variants (factor ``0.1``, divide by 10)
- Creatinine -> ``PENDING``
    - Recognises documented units (``µmol/L``, ``mg/dL`` ASCII/Unicode variants)
      without inventing unapproved grading thresholds or canonical conversions.

Unsupported, ambiguous, or analyte-incompatible units are explicitly rejected
with ``unit_supported=False`` and ``normalised_value=None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any, Optional, Union

from .interface import (
    CANONICAL_UNITS,
    CREATININE_PENDING_NOTE,
    AnalyteType,
    LabNormalisationRequest,
    LabNormalisationResult,
)

# ---------------------------------------------------------------------------
# Explicit ASCII & Unicode Unit Recognition Tables (exact Decimal factors)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitSpec:
    """Explicitly recognised unit mapping for a specific analyte."""

    canonical_label: str
    factor_decimal: Optional[Decimal]  # None indicates PENDING canonical conversion
    note: str


def _canonical_unit_key(raw_unit: str) -> str:
    """
    Normalise benign whitespace and Unicode micro/superscript glyphs while
    preserving alphabetic case distinctions (e.g. mass ``g/L`` vs cell-count ``G/L``).
    """
    cleaned = raw_unit.strip()
    cleaned = cleaned.replace("\u00a0", " ")
    # Collapse spaces around slashes and multiplication signs cleanly
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = cleaned.replace("\u03bc", "\u00b5")  # Greek mu -> micro sign
    cleaned = cleaned.replace("\u00d7", "x")       # Multiplication sign -> x
    cleaned = re.sub(r"\bx\s+", "x", cleaned)      # "x 10^9/L" -> "x10^9/L"
    cleaned = cleaned.replace("\u2079", "^9")      # Unicode superscript 9
    cleaned = cleaned.replace("\u00b3", "^3")      # Unicode superscript 3
    return cleaned


_CELL_COUNT_UNITS: dict[str, UnitSpec] = {
    # 10^9/L variants (canonical, factor 1)
    "10^9/L": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10^9/L."),
    "10^9/l": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10^9/L (case variant)."),
    "x10^9/L": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit x10^9/L."),
    "x10^9/l": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit x10^9/l."),
    "10*9/L": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10*9/L."),
    "10*9/l": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10*9/l."),
    "10e9/L": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10e9/L."),
    "10E9/L": UnitSpec("10^9/L", Decimal("1"), "Already in canonical unit 10E9/L."),
    "G/L": UnitSpec("10^9/L", Decimal("1"), "G/L (giga/L) is numerically equivalent to 10^9/L."),
    # 10^3/µL equivalents (numerically equal to 10^9/L, factor 1)
    "10^3/µL": UnitSpec("10^3/µL", Decimal("1"), "10^3/µL is numerically equivalent to 10^9/L (factor 1.0)."),
    "10^3/µl": UnitSpec("10^3/µL", Decimal("1"), "10^3/µl is numerically equivalent to 10^9/L (factor 1.0)."),
    "10^3/uL": UnitSpec("10^3/uL", Decimal("1"), "10^3/uL (ASCII) is numerically equivalent to 10^9/L (factor 1.0)."),
    "10^3/ul": UnitSpec("10^3/uL", Decimal("1"), "10^3/ul (ASCII) is numerically equivalent to 10^9/L (factor 1.0)."),
    "x10^3/µL": UnitSpec("10^3/µL", Decimal("1"), "x10^3/µL is numerically equivalent to 10^9/L (factor 1.0)."),
    "x10^3/uL": UnitSpec("10^3/uL", Decimal("1"), "x10^3/uL is numerically equivalent to 10^9/L (factor 1.0)."),
    "10*3/µL": UnitSpec("10^3/µL", Decimal("1"), "10*3/µL is numerically equivalent to 10^9/L (factor 1.0)."),
    "10*3/uL": UnitSpec("10^3/uL", Decimal("1"), "10*3/uL is numerically equivalent to 10^9/L (factor 1.0)."),
    "K/µL": UnitSpec("K/µL", Decimal("1"), "K/µL is numerically equivalent to 10^9/L (factor 1.0)."),
    "K/uL": UnitSpec("K/uL", Decimal("1"), "K/uL is numerically equivalent to 10^9/L (factor 1.0)."),
    "K/ul": UnitSpec("K/uL", Decimal("1"), "K/ul is numerically equivalent to 10^9/L (factor 1.0)."),
    # /µL equivalents (divide by 1,000 -> factor 0.001)
    "/µL": UnitSpec("/µL", Decimal("0.001"), "Converted /µL to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "/µl": UnitSpec("/µL", Decimal("0.001"), "Converted /µl to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "/uL": UnitSpec("/uL", Decimal("0.001"), "Converted /uL (ASCII) to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "/ul": UnitSpec("/uL", Decimal("0.001"), "Converted /ul (ASCII) to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "cells/µL": UnitSpec("cells/µL", Decimal("0.001"), "Converted cells/µL to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "cells/uL": UnitSpec("cells/uL", Decimal("0.001"), "Converted cells/uL to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "1/µL": UnitSpec("1/µL", Decimal("0.001"), "Converted 1/µL to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "1/uL": UnitSpec("1/uL", Decimal("0.001"), "Converted 1/uL to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "/mm3": UnitSpec("/mm3", Decimal("0.001"), "Converted /mm3 to 10^9/L by dividing by 1,000 (factor 0.001)."),
    "/mm^3": UnitSpec("/mm^3", Decimal("0.001"), "Converted /mm^3 to 10^9/L by dividing by 1,000 (factor 0.001)."),
}

_HAEMOGLOBIN_UNITS: dict[str, UnitSpec] = {
    "g/dL": UnitSpec("g/dL", Decimal("1"), "Already in canonical unit g/dL."),
    "g/dl": UnitSpec("g/dL", Decimal("1"), "Already in canonical unit g/dL (case variant)."),
    "gm/dL": UnitSpec("g/dL", Decimal("1"), "gm/dL is equivalent to canonical unit g/dL."),
    "gm/dl": UnitSpec("g/dL", Decimal("1"), "gm/dl is equivalent to canonical unit g/dL."),
    "g/100mL": UnitSpec("g/dL", Decimal("1"), "g/100mL is equivalent to canonical unit g/dL."),
    "g/100ml": UnitSpec("g/dL", Decimal("1"), "g/100ml is equivalent to canonical unit g/dL."),
    "g/L": UnitSpec("g/L", Decimal("0.1"), "Converted g/L to g/dL by dividing by 10 (factor 0.1)."),
    "g/l": UnitSpec("g/L", Decimal("0.1"), "Converted g/l to g/dL by dividing by 10 (factor 0.1)."),
    "gm/L": UnitSpec("gm/L", Decimal("0.1"), "Converted gm/L to g/dL by dividing by 10 (factor 0.1)."),
    "gm/l": UnitSpec("gm/L", Decimal("0.1"), "Converted gm/l to g/dL by dividing by 10 (factor 0.1)."),
}

_CREATININE_UNITS: dict[str, UnitSpec] = {
    "µmol/L": UnitSpec("µmol/L", None, CREATININE_PENDING_NOTE),
    "µmol/l": UnitSpec("µmol/L", None, CREATININE_PENDING_NOTE),
    "umol/L": UnitSpec("umol/L", None, CREATININE_PENDING_NOTE),
    "umol/l": UnitSpec("umol/L", None, CREATININE_PENDING_NOTE),
    "mg/dL": UnitSpec("mg/dL", None, CREATININE_PENDING_NOTE),
    "mg/dl": UnitSpec("mg/dL", None, CREATININE_PENDING_NOTE),
}

RECOGNISED_UNITS_BY_ANALYTE: dict[AnalyteType, dict[str, UnitSpec]] = {
    AnalyteType.PLATELETS: _CELL_COUNT_UNITS,
    AnalyteType.NEUTROPHILS: _CELL_COUNT_UNITS,
    AnalyteType.LYMPHOCYTES: _CELL_COUNT_UNITS,
    AnalyteType.HAEMOGLOBIN: _HAEMOGLOBIN_UNITS,
    AnalyteType.CREATININE: _CREATININE_UNITS,
}

# Canonical unit labels displayed in error messages
EXPECTED_UNIT_LABELS: dict[AnalyteType, list[str]] = {
    AnalyteType.PLATELETS: ["10^9/L", "10^3/µL", "/µL"],
    AnalyteType.NEUTROPHILS: ["10^9/L", "10^3/µL", "/µL"],
    AnalyteType.LYMPHOCYTES: ["10^9/L", "10^3/µL", "/µL"],
    AnalyteType.HAEMOGLOBIN: ["g/dL", "g/L"],
    AnalyteType.CREATININE: ["µmol/L", "mg/dL"],
}


def parse_analyte(analyte: Union[AnalyteType, str]) -> AnalyteType:
    """
    Resolve an analyte name or enum to :class:`AnalyteType`.

    Rejects unsupported analytes loudly with ``ValueError`` (zero silent aliasing).
    """
    if isinstance(analyte, AnalyteType):
        return analyte
    if not isinstance(analyte, str) or not analyte.strip():
        raise ValueError(f"Unsupported or empty analyte: {analyte!r}")
    token = analyte.strip().upper()
    try:
        return AnalyteType(token)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported analyte {analyte!r}; expected one of {[a.value for a in AnalyteType]}."
        ) from exc


def resolve_unit_spec(analyte: AnalyteType, raw_unit: str) -> Optional[UnitSpec]:
    """
    Look up an explicitly recognised ASCII or Unicode unit variant for *analyte*.

    Returns ``None`` if the unit is blank, unknown, or incompatible with *analyte*.
    """
    if not isinstance(raw_unit, str) or not raw_unit.strip():
        return None
    key = _canonical_unit_key(raw_unit)
    return RECOGNISED_UNITS_BY_ANALYTE[analyte].get(key)


def to_exact_decimal(value: Any, *, field_name: str = "value") -> Decimal:
    """
    Validate a finite numeric input (rejecting bool/None/NaN/Inf/non-numeric)
    and return an exact :class:`decimal.Decimal`.
    """
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{field_name} must be a finite numeric value, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{field_name} could not be parsed as Decimal: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return dec


def _decimal_to_clean_float(dec: Decimal) -> float:
    """Convert a Decimal to a standard JSON-safe Python float without artifacts."""
    return float(dec.normalize())


def normalise_value_and_lln(
    *,
    analyte: AnalyteType,
    original_value: float | int,
    original_unit: str,
    lln: Optional[float | int] = None,
    lln_unit: Optional[str] = None,
) -> tuple[LabNormalisationResult, Optional[Decimal], Optional[Decimal]]:
    """
    Normalise both a laboratory measurement and its LLN consistently in exact Decimal.

    Returns
    -------
    tuple[LabNormalisationResult, Optional[Decimal], Optional[Decimal]]
        ``(normalisation_result, normalised_value_decimal, normalised_lln_decimal)``.
    """
    val_dec = to_exact_decimal(original_value, field_name="original_value")
    if val_dec < Decimal("0"):
        raise ValueError(f"original_value must be >= 0, got {original_value!r}")

    if not isinstance(original_unit, str) or not original_unit.strip():
        raise ValueError("original_unit must be a non-empty string")

    val_float = float(val_dec)
    canonical_unit = CANONICAL_UNITS[analyte]

    val_spec = resolve_unit_spec(analyte, original_unit)
    if val_spec is None:
        expected = EXPECTED_UNIT_LABELS[analyte]
        result = LabNormalisationResult(
            analyte=analyte,
            original_value=val_float,
            original_unit=original_unit,
            normalised_value=None,
            normalised_unit=canonical_unit,
            conversion_applied=False,
            conversion_factor=None,
            normalisation_note=(
                f"Unsupported unit {original_unit!r} for analyte {analyte.value}; "
                f"expected one of {expected}."
            ),
            unit_supported=False,
        )
        return result, None, None

    # Validate optional lln_unit even before Creatinine check
    effective_lln_unit = original_unit if lln_unit is None else lln_unit
    lln_spec = resolve_unit_spec(analyte, effective_lln_unit) if lln is not None else val_spec
    if lln is not None and lln_spec is None:
        expected = EXPECTED_UNIT_LABELS[analyte]
        result = LabNormalisationResult(
            analyte=analyte,
            original_value=val_float,
            original_unit=original_unit,
            normalised_value=None,
            normalised_unit=canonical_unit,
            conversion_applied=False,
            conversion_factor=None,
            normalisation_note=(
                f"Unsupported LLN unit {effective_lln_unit!r} for analyte {analyte.value}; "
                f"expected one of {expected}."
            ),
            unit_supported=False,
        )
        return result, None, None

    # Creatinine unit recognised, but canonical conversion/grading is PENDING clarification
    if analyte == AnalyteType.CREATININE or val_spec.factor_decimal is None:
        lln_dec = to_exact_decimal(lln, field_name="lln") if lln is not None else None
        result = LabNormalisationResult(
            analyte=analyte,
            original_value=val_float,
            original_unit=original_unit,
            normalised_value=None,
            normalised_unit=canonical_unit,
            conversion_applied=False,
            conversion_factor=None,
            normalisation_note=CREATININE_PENDING_NOTE,
            unit_supported=True,
        )
        return result, None, lln_dec

    # Normalise value using exact Decimal multiplication
    norm_val_dec = val_dec * val_spec.factor_decimal
    norm_val_float = _decimal_to_clean_float(norm_val_dec)
    factor_float = float(val_spec.factor_decimal)
    conversion_applied = val_spec.factor_decimal != Decimal("1")

    norm_lln_dec: Optional[Decimal] = None
    if lln is not None:
        lln_raw_dec = to_exact_decimal(lln, field_name="lln")
        assert lln_spec is not None and lln_spec.factor_decimal is not None
        norm_lln_dec = lln_raw_dec * lln_spec.factor_decimal

    note = val_spec.note
    if conversion_applied:
        note = (
            f"Normalised {val_float} {original_unit} -> {norm_val_float} {canonical_unit} "
            f"(factor {factor_float})."
        )

    result = LabNormalisationResult(
        analyte=analyte,
        original_value=val_float,
        original_unit=original_unit,
        normalised_value=norm_val_float,
        normalised_unit=canonical_unit,
        conversion_applied=conversion_applied,
        conversion_factor=factor_float,
        normalisation_note=note,
        unit_supported=True,
    )
    return result, norm_val_dec, norm_lln_dec


def normalise_lab(
    request: Union[LabNormalisationRequest, dict[str, Any]],
) -> LabNormalisationResult:
    """
    Normalise a laboratory measurement to the analyte's canonical unit.

    Accepts a :class:`LabNormalisationRequest` or a matching ``dict`` payload.
    Unsupported or analyte-incompatible units return ``unit_supported=False``
    with ``normalised_value=None``. Invalid numerical inputs or unsupported
    analytes raise ``ValueError``.
    """
    if isinstance(request, dict):
        analyte = parse_analyte(request.get("analyte", ""))
        original_value = request.get("original_value")
        original_unit = request.get("original_unit", "")
        original_lln = request.get("original_lln", request.get("lln"))
        lln_unit = request.get("lln_unit")
    elif isinstance(request, LabNormalisationRequest):
        analyte = parse_analyte(request.analyte)
        original_value = request.original_value
        original_unit = request.original_unit
        original_lln = request.original_lln
        lln_unit = None
    else:
        raise TypeError(
            f"normalise_lab expects LabNormalisationRequest or dict, got {type(request).__name__!r}"
        )

    if original_lln is not None:
        lln_dec = to_exact_decimal(original_lln, field_name="original_lln")
        if lln_dec <= Decimal("0"):
            raise ValueError(f"original_lln must be > 0, got {original_lln!r}")

    norm_result, _, _ = normalise_value_and_lln(
        analyte=analyte,
        original_value=original_value,  # type: ignore[arg-type]
        original_unit=original_unit,
        lln=original_lln,
        lln_unit=lln_unit,
    )
    return norm_result


__all__ = [
    "EXPECTED_UNIT_LABELS",
    "RECOGNISED_UNITS_BY_ANALYTE",
    "UnitSpec",
    "normalise_lab",
    "normalise_value_and_lln",
    "parse_analyte",
    "resolve_unit_spec",
    "to_exact_decimal",
]
