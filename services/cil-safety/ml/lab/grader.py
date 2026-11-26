"""
Deterministic laboratory CTCAE toxicity grading and reconciliation-output engine.
Author: Mehraab Singh (ML Owner)

Implements the sprint-specified deterministic CTCAE toxicity rules for:
- Platelets (10^9/L)
- Neutrophils (10^9/L)
- Lymphocytes (10^9/L)
- Haemoglobin (g/dL; Grade 4 explicitly not graded in this sprint)
- Creatinine (explicitly PENDING clarification — returns CTCAEGrade.PENDING = -2)

DISCLAIMER: Uses simplified sprint-specific clinical grading rules for the fictional
RZ-SIM-001 demonstration study. Does NOT claim full NCI CTCAE v5.0 compliance or
clinical device validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Any, Optional, Sequence, Union

import pandas as pd

from .interface import (
    CANONICAL_UNITS,
    CREATININE_PENDING_NOTE,
    AnalyteType,
    CTCAEGrade,
    GradingStatus,
    LabGradeResult,
    LabGradingRequest,
    LabReconciliationRecord,
    validate_lab_request,
)
from .normalizer import (
    EXPECTED_UNIT_LABELS,
    normalise_value_and_lln,
    parse_analyte,
    resolve_unit_spec,
    to_exact_decimal,
)

LAB_RULE_VERSION: str = "CIL-CTCAE-SPRINT-v0.3-DEMO"
_ISO_FULL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class ThresholdSpec:
    """Exact Decimal CTCAE threshold bounds in canonical units for one analyte."""

    canonical_unit: str
    grade_2_cutoff: Decimal  # Grade 1: < LLN and >= grade_2_cutoff
    grade_3_cutoff: Decimal  # Grade 2: < grade_2_cutoff and >= grade_3_cutoff
    grade_4_cutoff: Optional[Decimal]  # Grade 3: < grade_3_cutoff [and >= grade_4_cutoff]
    ae_term_id: str
    ae_preferred_term: str
    grade_4_note: str = ""


ANALYTE_THRESHOLD_SPECS: dict[AnalyteType, ThresholdSpec] = {
    AnalyteType.PLATELETS: ThresholdSpec(
        canonical_unit="10^9/L",
        grade_2_cutoff=Decimal("75"),
        grade_3_cutoff=Decimal("50"),
        grade_4_cutoff=Decimal("25"),
        ae_term_id="CIL-AE-001",
        ae_preferred_term="Thrombocytopenia",
    ),
    AnalyteType.NEUTROPHILS: ThresholdSpec(
        canonical_unit="10^9/L",
        grade_2_cutoff=Decimal("1.5"),
        grade_3_cutoff=Decimal("1.0"),
        grade_4_cutoff=Decimal("0.5"),
        ae_term_id="CIL-AE-002",
        ae_preferred_term="Neutropenia",
    ),
    AnalyteType.LYMPHOCYTES: ThresholdSpec(
        canonical_unit="10^9/L",
        grade_2_cutoff=Decimal("0.8"),
        grade_3_cutoff=Decimal("0.5"),
        grade_4_cutoff=Decimal("0.2"),
        ae_term_id="CIL-AE-003",
        ae_preferred_term="Lymphopenia",
    ),
    AnalyteType.HAEMOGLOBIN: ThresholdSpec(
        canonical_unit="g/dL",
        grade_2_cutoff=Decimal("10"),
        grade_3_cutoff=Decimal("8"),
        grade_4_cutoff=None,  # Explicitly not graded in this sprint
        ae_term_id="CIL-AE-004",
        ae_preferred_term="Anaemia",
        grade_4_note=" (Grade 4 not graded in this sprint; clinical review recommended)",
    ),
}

# Documented analyte -> demonstration dictionary AE term mapping for Tanmay's reconciliation engine
ANALYTE_AE_MAPPING: dict[AnalyteType, dict[str, Optional[str]]] = {
    AnalyteType.PLATELETS: {
        "term_id": "CIL-AE-001",
        "preferred_term": "Thrombocytopenia",
        "status": "ACTIVE",
        "notes": "Primary reconciliation target for Grade >= 3 decreased platelets.",
    },
    AnalyteType.NEUTROPHILS: {
        "term_id": "CIL-AE-002",
        "preferred_term": "Neutropenia",
        "status": "ACTIVE",
        "notes": "Primary reconciliation target for Grade >= 3 decreased neutrophils (ANC).",
    },
    AnalyteType.LYMPHOCYTES: {
        "term_id": "CIL-AE-003",
        "preferred_term": "Lymphopenia",
        "status": "ACTIVE",
        "notes": "Primary reconciliation target for Grade >= 3 decreased lymphocytes.",
    },
    AnalyteType.HAEMOGLOBIN: {
        "term_id": "CIL-AE-004",
        "preferred_term": "Anaemia",
        "status": "ACTIVE",
        "notes": "Primary reconciliation target for Grade 3 decreased haemoglobin (< 8.0 g/dL).",
    },
    AnalyteType.CREATININE: {
        "term_id": "CIL-RE-001",
        "preferred_term": "Elevated Creatinine",
        "status": "PENDING_CLARIFICATION",
        "notes": "Lab grading thresholds are PENDING Q1; excluded from primary reconciliation scoring.",
    },
}


def _parse_grading_inputs(
    request: Union[LabGradingRequest, dict[str, Any]],
) -> tuple[AnalyteType, float, str, Optional[float], Optional[str]]:
    """Validate structural/numeric request fields and extract typed inputs."""
    if isinstance(request, dict):
        errors = validate_lab_request(request)
        if errors:
            msg = "; ".join(f"{e.field}: {e.message} ({e.code})" for e in errors)
            raise ValueError(f"Invalid laboratory grading request: {msg}")
        analyte = parse_analyte(request["analyte"])
        return (
            analyte,
            float(request["original_value"]),
            str(request["original_unit"]),
            float(request["lln"]) if request.get("lln") is not None else None,
            str(request["lln_unit"]) if request.get("lln_unit") is not None else None,
        )

    if isinstance(request, LabGradingRequest):
        errors = validate_lab_request(request)
        if errors:
            msg = "; ".join(f"{e.field}: {e.message} ({e.code})" for e in errors)
            raise ValueError(f"Invalid laboratory grading request: {msg}")
        return (
            request.analyte,
            float(request.original_value),
            str(request.original_unit),
            float(request.lln) if request.lln is not None else None,
            request.lln_unit,
        )

    raise TypeError(
        f"grade_lab expects LabGradingRequest or dict, got {type(request).__name__!r}"
    )


def _normalise_optional_uln(
    *,
    analyte: AnalyteType,
    uln: Optional[float],
    uln_unit: Optional[str],
    default_unit: str,
) -> tuple[bool, Optional[Decimal], Optional[str]]:
    """Normalise optional ULN (LBSTNRHI) when provided alongside a lab record."""
    if uln is None:
        return True, None, None
    uln_dec = to_exact_decimal(uln, field_name="uln")
    effective_unit = default_unit if uln_unit is None else uln_unit
    spec = resolve_unit_spec(analyte, effective_unit)
    if spec is None:
        return False, None, f"Unsupported ULN unit {effective_unit!r} for analyte {analyte.value}."
    if spec.factor_decimal is None:
        return True, uln_dec, None
    return True, uln_dec * spec.factor_decimal, None


def _build_unknown_result(
    *,
    analyte: AnalyteType,
    original_value: float,
    original_unit: str,
    original_lln: Optional[float],
    lln_unit: Optional[str],
    value_norm: Optional[float],
    lln_norm: Optional[float],
    rationale: str,
    grading_status: GradingStatus,
    unit_supported: bool,
    contradictory_lln: bool,
) -> LabGradeResult:
    return LabGradeResult(
        analyte=analyte,
        original_value=original_value,
        original_unit=original_unit,
        original_lln=original_lln,
        lln_unit=lln_unit,
        value_norm=value_norm,
        unit_norm=CANONICAL_UNITS[analyte],
        lln=lln_norm,
        grade=CTCAEGrade.UNKNOWN,
        grade_label=CTCAEGrade.UNKNOWN.name,
        grading_status=grading_status,
        grade_rationale=rationale,
        contradictory_lln=contradictory_lln,
        unit_supported=unit_supported,
        pending_clarification=False,
        requires_clinical_review=True,
        rule_version=LAB_RULE_VERSION,
    )


def grade_lab(
    request: Union[LabGradingRequest, dict[str, Any]],
    *,
    uln: Optional[float] = None,
    uln_unit: Optional[str] = None,
) -> LabGradeResult:
    """
    Normalise and deterministically assign a simplified CTCAE toxicity grade.

    Parameters
    ----------
    request:
        :class:`LabGradingRequest` or matching dictionary containing ``analyte``,
        ``original_value``, ``original_unit``, and ``lln``.
    uln:
        Optional upper limit of normal used to detect contradictory reference
        intervals (``LLN >= ULN``).
    uln_unit:
        Optional unit for *uln*; defaults to ``original_unit``.
    """
    analyte, original_value, original_unit, original_lln, lln_unit = _parse_grading_inputs(
        request
    )

    norm_res, val_dec, lln_dec = normalise_value_and_lln(
        analyte=analyte,
        original_value=original_value,
        original_unit=original_unit,
        lln=original_lln,
        lln_unit=lln_unit,
    )

    if not norm_res.unit_supported:
        return _build_unknown_result(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=None,
            lln_norm=None,
            rationale=norm_res.normalisation_note,
            grading_status=GradingStatus.UNSUPPORTED_UNIT,
            unit_supported=False,
            contradictory_lln=False,
        )

    uln_unit_ok, uln_dec, uln_err = _normalise_optional_uln(
        analyte=analyte,
        uln=uln,
        uln_unit=uln_unit,
        default_unit=original_unit,
    )
    if not uln_unit_ok:
        return _build_unknown_result(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=None,
            lln_norm=None,
            rationale=uln_err or f"Unsupported ULN unit for {analyte.value}.",
            grading_status=GradingStatus.UNSUPPORTED_UNIT,
            unit_supported=False,
            contradictory_lln=False,
        )

    # Creatinine grading thresholds are explicitly PENDING clarification (Q1)
    if analyte == AnalyteType.CREATININE:
        if uln_dec is not None and (
            uln_dec <= Decimal("0") or (lln_dec is not None and uln_dec <= lln_dec)
        ):
            return _build_unknown_result(
                analyte=analyte,
                original_value=original_value,
                original_unit=original_unit,
                original_lln=original_lln,
                lln_unit=lln_unit,
                value_norm=original_value,
                lln_norm=original_lln,
                rationale=(
                    f"Contradictory reference limits for CREATININE "
                    f"(LLN={original_lln}, ULN={uln}); manual reference range verification required."
                ),
                grading_status=GradingStatus.CONTRADICTORY_LLN,
                unit_supported=True,
                contradictory_lln=True,
            )

        return LabGradeResult(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=original_value,
            unit_norm=CANONICAL_UNITS[AnalyteType.CREATININE],
            lln=original_lln,
            grade=CTCAEGrade.PENDING,
            grade_label=CTCAEGrade.PENDING.name,
            grading_status=GradingStatus.PENDING_CLARIFICATION,
            grade_rationale=CREATININE_PENDING_NOTE,
            contradictory_lln=False,
            unit_supported=True,
            pending_clarification=True,
            requires_clinical_review=True,
            rule_version=LAB_RULE_VERSION,
        )

    assert val_dec is not None
    spec = ANALYTE_THRESHOLD_SPECS[analyte]
    val_norm = norm_res.normalised_value
    lln_norm = float(lln_dec.normalize()) if lln_dec is not None else None

    # Validate reference limit existence and physiological consistency
    if lln_dec is None or lln_dec <= Decimal("0"):
        return _build_unknown_result(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=val_norm,
            lln_norm=lln_norm,
            rationale=(
                f"Missing or non-positive LLN ({original_lln!r}) for {analyte.value}; "
                "LLN is required to separate Grade 1 (< LLN) from Normal (>= LLN)."
            ),
            grading_status=GradingStatus.CONTRADICTORY_LLN,
            unit_supported=True,
            contradictory_lln=True,
        )

    if lln_dec <= spec.grade_2_cutoff:
        return _build_unknown_result(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=val_norm,
            lln_norm=lln_norm,
            rationale=(
                f"Contradictory LLN {lln_norm} {spec.canonical_unit} is not above "
                f"{analyte.value} Grade 2 threshold ({float(spec.grade_2_cutoff)} "
                f"{spec.canonical_unit}); manual lab reference range verification required."
            ),
            grading_status=GradingStatus.CONTRADICTORY_LLN,
            unit_supported=True,
            contradictory_lln=True,
        )

    if uln_dec is not None and (uln_dec <= Decimal("0") or uln_dec <= lln_dec):
        return _build_unknown_result(
            analyte=analyte,
            original_value=original_value,
            original_unit=original_unit,
            original_lln=original_lln,
            lln_unit=lln_unit,
            value_norm=val_norm,
            lln_norm=lln_norm,
            rationale=(
                f"Contradictory reference limits for {analyte.value} "
                f"(normalised LLN={lln_norm} >= ULN={float(uln_dec.normalize())}); "
                "manual lab reference range verification required."
            ),
            grading_status=GradingStatus.CONTRADICTORY_LLN,
            unit_supported=True,
            contradictory_lln=True,
        )

    prefix = f"{norm_res.normalisation_note} " if norm_res.conversion_applied else ""
    if spec.grade_4_cutoff is not None and val_dec < spec.grade_4_cutoff:
        grade = CTCAEGrade.GRADE_4
        rationale = (
            f"{prefix}Value {val_norm} {spec.canonical_unit} < {float(spec.grade_4_cutoff)} "
            f"{spec.canonical_unit} -> CTCAE Grade 4 {spec.ae_preferred_term}."
        )
    elif val_dec < spec.grade_3_cutoff:
        grade = CTCAEGrade.GRADE_3
        bound_note = (
            f"{float(spec.grade_4_cutoff)} <= {val_norm} < {float(spec.grade_3_cutoff)}"
            if spec.grade_4_cutoff is not None
            else f"{val_norm} < {float(spec.grade_3_cutoff)}"
        )
        rationale = (
            f"{prefix}{bound_note} {spec.canonical_unit} -> CTCAE Grade 3 "
            f"{spec.ae_preferred_term}{spec.grade_4_note}."
        )
    elif val_dec < spec.grade_2_cutoff:
        grade = CTCAEGrade.GRADE_2
        rationale = (
            f"{prefix}{float(spec.grade_3_cutoff)} <= {val_norm} < {float(spec.grade_2_cutoff)} "
            f"{spec.canonical_unit} -> CTCAE Grade 2 {spec.ae_preferred_term}."
        )
    elif val_dec < lln_dec:
        grade = CTCAEGrade.GRADE_1
        rationale = (
            f"{prefix}{float(spec.grade_2_cutoff)} <= {val_norm} < LLN ({lln_norm}) "
            f"{spec.canonical_unit} -> CTCAE Grade 1 {spec.ae_preferred_term}."
        )
    else:
        grade = CTCAEGrade.NORMAL
        rationale = (
            f"{prefix}Value {val_norm} {spec.canonical_unit} >= LLN ({lln_norm}) "
            f"{spec.canonical_unit} -> Provisional Grade 0 (NORMAL, within reference limits)."
        )

    requires_review = grade in (CTCAEGrade.GRADE_3, CTCAEGrade.GRADE_4)

    return LabGradeResult(
        analyte=analyte,
        original_value=original_value,
        original_unit=original_unit,
        original_lln=original_lln,
        lln_unit=lln_unit,
        value_norm=val_norm,
        unit_norm=spec.canonical_unit,
        lln=lln_norm,
        grade=grade,
        grade_label=grade.name,
        grading_status=GradingStatus.GRADED,
        grade_rationale=rationale,
        contradictory_lln=False,
        unit_supported=True,
        pending_clarification=False,
        requires_clinical_review=requires_review,
        rule_version=LAB_RULE_VERSION,
    )


def grade_labs_batch(
    requests: Sequence[Union[LabGradingRequest, dict[str, Any]]],
) -> list[LabGradeResult]:
    """Deterministically grade a sequence of validated :class:`LabGradingRequest` or dict records."""
    return [grade_lab(req) for req in requests]


def _extract_optional_float(raw: Any) -> Any:
    """Convert CSV/DataFrame missing values cleanly to None while keeping invalid values visible."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, str) and raw.strip() == "":
        return None
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return raw
    return raw


def _build_reconciliation_record_from_row(row: dict[str, Any], min_grade: int) -> LabReconciliationRecord:
    """Grade one SDTM-style LB row safely and convert to :class:`LabReconciliationRecord`."""
    lb_seq = str(row.get("LBSEQ", row.get("lb_seq", ""))).strip() or "UNKNOWN_LBSEQ"
    usubjid = str(row.get("USUBJID", row.get("usubjid", ""))).strip() or "UNKNOWN_USUBJID"
    raw_analyte = str(row.get("LBTEST", row.get("analyte", ""))).strip()
    raw_unit = str(row.get("LBUNIT", row.get("original_unit", ""))).strip()
    lbdtc_raw = row.get("LBDTC", row.get("lbdtc", ""))
    lbdtc = "" if lbdtc_raw is None or (isinstance(lbdtc_raw, float) and pd.isna(lbdtc_raw)) else str(lbdtc_raw)
    is_partial = bool(lbdtc) and not bool(_ISO_FULL_DATE_RE.match(lbdtc))

    raw_val = _extract_optional_float(row.get("LBRESN", row.get("original_value")))
    raw_lln = _extract_optional_float(row.get("LBSTNRLO", row.get("lln")))
    raw_uln = _extract_optional_float(row.get("LBSTNRHI", row.get("uln")))
    lln_unit = row.get("lln_unit")

    try:
        analyte_enum = parse_analyte(raw_analyte)
    except ValueError as exc:
        return LabReconciliationRecord(
            lb_seq=lb_seq,
            usubjid=usubjid,
            analyte=raw_analyte or "UNKNOWN",
            lbdtc=lbdtc,
            is_partial_date=is_partial,
            original_value=raw_val if isinstance(raw_val, (int, float)) else None,
            original_unit=raw_unit or "MISSING",
            value_norm=None,
            unit_norm="UNKNOWN",
            lln_norm=None,
            grade=CTCAEGrade.UNKNOWN,
            grade_label=CTCAEGrade.UNKNOWN.name,
            grading_status=GradingStatus.INVALID_INPUT,
            matching_term_id=None,
            matching_preferred_term=None,
            eligible_for_reconciliation=False,
            is_unresolved=True,
            unresolved_reason=str(exc),
            rule_version=LAB_RULE_VERSION,
        )

    mapping = ANALYTE_AE_MAPPING[analyte_enum]
    try:
        req = {
            "analyte": analyte_enum,
            "original_value": raw_val,
            "original_unit": raw_unit,
            "lln": raw_lln,
            "lln_unit": lln_unit,
            "usubjid": usubjid,
            "lb_seq": lb_seq,
        }
        uln_val = float(raw_uln) if isinstance(raw_uln, (int, float)) else None
        if raw_uln is not None and not isinstance(raw_uln, (int, float)):
            raise ValueError(f"Non-numeric ULN {raw_uln!r}")
        graded = grade_lab(req, uln=uln_val)
    except ValueError as exc:
        return LabReconciliationRecord(
            lb_seq=lb_seq,
            usubjid=usubjid,
            analyte=analyte_enum,
            lbdtc=lbdtc,
            is_partial_date=is_partial,
            original_value=raw_val if isinstance(raw_val, (int, float)) else None,
            original_unit=raw_unit or "MISSING",
            value_norm=None,
            unit_norm=CANONICAL_UNITS[analyte_enum],
            lln_norm=None,
            grade=CTCAEGrade.UNKNOWN,
            grade_label=CTCAEGrade.UNKNOWN.name,
            grading_status=GradingStatus.INVALID_INPUT,
            matching_term_id=mapping["term_id"],
            matching_preferred_term=mapping["preferred_term"],
            eligible_for_reconciliation=False,
            is_unresolved=True,
            unresolved_reason=str(exc),
            rule_version=LAB_RULE_VERSION,
        )

    is_unresolved = (
        graded.pending_clarification
        or not graded.unit_supported
        or graded.contradictory_lln
        or graded.grade in (CTCAEGrade.UNKNOWN, CTCAEGrade.PENDING)
    )
    eligible = (not is_unresolved) and (int(graded.grade) >= min_grade)
    unresolved_reason = graded.grade_rationale if is_unresolved else None

    return LabReconciliationRecord(
        lb_seq=lb_seq,
        usubjid=usubjid,
        analyte=analyte_enum,
        lbdtc=lbdtc,
        is_partial_date=is_partial,
        original_value=graded.original_value,
        original_unit=graded.original_unit or raw_unit,
        value_norm=graded.value_norm,
        unit_norm=graded.unit_norm,
        lln_norm=graded.lln,
        grade=graded.grade,
        grade_label=graded.grade_label or graded.grade.name,
        grading_status=graded.grading_status or GradingStatus.GRADED,
        matching_term_id=mapping["term_id"],
        matching_preferred_term=mapping["preferred_term"],
        eligible_for_reconciliation=eligible,
        is_unresolved=is_unresolved,
        unresolved_reason=unresolved_reason,
        rule_version=graded.rule_version,
    )


def prepare_lab_reconciliation_outputs(
    records_or_df: Union[pd.DataFrame, Sequence[dict[str, Any]]],
    *,
    min_grade: int = 3,
) -> list[LabReconciliationRecord]:
    """
    Produce stable, reconciliation-ready ML lab records for Tanmay's engine.

    Preserves partial dates verbatim (e.g. ``YYYY-MM``), links analytes to their
    target ``CIL-*`` AE preferred terms, and marks unsupported/pending rows cleanly.
    """
    if isinstance(records_or_df, pd.DataFrame):
        rows = records_or_df.to_dict(orient="records")
    else:
        rows = list(records_or_df)
    return [_build_reconciliation_record_from_row(row, min_grade=min_grade) for row in rows]


def grade_lb_dataframe(lb_df: pd.DataFrame, *, min_grade: int = 3) -> pd.DataFrame:
    """
    Grade an SDTM-style ``LB`` DataFrame non-destructively and return an enriched copy.

    Preserves all original columns (including ``LBDTC`` partial dates) and appends
    normalised values, CTCAE grades, grading status, mapped AE terms, and flags.
    """
    records = prepare_lab_reconciliation_outputs(lb_df, min_grade=min_grade)
    out = lb_df.copy()
    out["LBVALUE_NORM"] = [r.value_norm for r in records]
    out["LBUNIT_NORM"] = [r.unit_norm for r in records]
    out["LBSTNRLO_NORM"] = [r.lln_norm for r in records]
    out["CTCAE_GRADE"] = [int(r.grade) for r in records]
    out["CTCAE_GRADE_LABEL"] = [r.grade_label for r in records]
    out["GRADING_STATUS"] = [r.grading_status.value for r in records]
    out["MATCHING_TERM_ID"] = [r.matching_term_id for r in records]
    out["MATCHING_PREFERRED_TERM"] = [r.matching_preferred_term for r in records]
    out["ELIGIBLE_FOR_RECONCILIATION"] = [r.eligible_for_reconciliation for r in records]
    out["IS_UNRESOLVED"] = [r.is_unresolved for r in records]
    out["IS_PARTIAL_DATE"] = [r.is_partial_date for r in records]
    out["RULE_VERSION"] = [r.rule_version for r in records]
    return out


__all__ = [
    "ANALYTE_AE_MAPPING",
    "ANALYTE_THRESHOLD_SPECS",
    "EXPECTED_UNIT_LABELS",
    "LAB_RULE_VERSION",
    "ThresholdSpec",
    "grade_lab",
    "grade_labs_batch",
    "grade_lb_dataframe",
    "prepare_lab_reconciliation_outputs",
]
