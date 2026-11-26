"""
Independent boundary, unit-conversion, edge-case, and reconciliation-output tests
for the deterministic clinical laboratory engine (`services/cil-safety/ml/lab/`).

Author: Mehraab Singh (ML Owner)

NOTE: Every expected grade and normalised value in the hand-built boundary table
is hard-coded explicitly from the sprint specification rather than computed by
calling the implementation under test.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from ml.lab import (
    ANALYTE_AE_MAPPING,
    LAB_RULE_VERSION,
    AnalyteType,
    CTCAEGrade,
    GradingStatus,
    LabGradingRequest,
    LabNormalisationRequest,
    grade_lab,
    grade_labs_batch,
    grade_lb_dataframe,
    normalise_lab,
    prepare_lab_reconciliation_outputs,
)


# ---------------------------------------------------------------------------
# Hand-built explicit acceptance boundary & conversion cases (>= 40 required)
# Tuple format:
#   (case_id, analyte, value, unit, lln, lln_unit, exp_value_norm, exp_unit_norm, exp_lln_norm, exp_grade)
# ---------------------------------------------------------------------------

HAND_BUILT_BOUNDARY_CASES: list[
    tuple[str, AnalyteType, float, str, float, str | None, float, str, float, CTCAEGrade]
] = [
    # --- Platelets (canonical 10^9/L; LLN=150; G1:<150,>=75; G2:<75,>=50; G3:<50,>=25; G4:<25) ---
    ("PLT-01-G4-BELOW", AnalyteType.PLATELETS, 24.9, "10^9/L", 150.0, None, 24.9, "10^9/L", 150.0, CTCAEGrade.GRADE_4),
    ("PLT-02-G4-AT-ZERO", AnalyteType.PLATELETS, 0.0, "10^9/L", 150.0, None, 0.0, "10^9/L", 150.0, CTCAEGrade.GRADE_4),
    ("PLT-03-G3-AT-25", AnalyteType.PLATELETS, 25.0, "10^9/L", 150.0, None, 25.0, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    ("PLT-04-G3-ABOVE-25", AnalyteType.PLATELETS, 25.1, "10^9/L", 150.0, None, 25.1, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    ("PLT-05-G3-BELOW-50", AnalyteType.PLATELETS, 49.9, "10^9/L", 150.0, None, 49.9, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    ("PLT-06-G2-AT-50", AnalyteType.PLATELETS, 50.0, "10^9/L", 150.0, None, 50.0, "10^9/L", 150.0, CTCAEGrade.GRADE_2),
    ("PLT-07-G2-ABOVE-50", AnalyteType.PLATELETS, 50.1, "10^9/L", 150.0, None, 50.1, "10^9/L", 150.0, CTCAEGrade.GRADE_2),
    ("PLT-08-G2-BELOW-75", AnalyteType.PLATELETS, 74.9, "10^9/L", 150.0, None, 74.9, "10^9/L", 150.0, CTCAEGrade.GRADE_2),
    ("PLT-09-G1-AT-75", AnalyteType.PLATELETS, 75.0, "10^9/L", 150.0, None, 75.0, "10^9/L", 150.0, CTCAEGrade.GRADE_1),
    ("PLT-10-G1-ABOVE-75", AnalyteType.PLATELETS, 75.1, "10^9/L", 150.0, None, 75.1, "10^9/L", 150.0, CTCAEGrade.GRADE_1),
    ("PLT-11-G1-BELOW-LLN", AnalyteType.PLATELETS, 149.9, "10^9/L", 150.0, None, 149.9, "10^9/L", 150.0, CTCAEGrade.GRADE_1),
    ("PLT-12-NORM-AT-LLN", AnalyteType.PLATELETS, 150.0, "10^9/L", 150.0, None, 150.0, "10^9/L", 150.0, CTCAEGrade.NORMAL),
    ("PLT-13-NORM-ABOVE-LLN", AnalyteType.PLATELETS, 150.1, "10^9/L", 150.0, None, 150.1, "10^9/L", 150.0, CTCAEGrade.NORMAL),
    # Platelets /µL and ASCII/Unicode variants
    ("PLT-14-UL-G4-BELOW-25K", AnalyteType.PLATELETS, 24999.0, "/µL", 150000.0, None, 24.999, "10^9/L", 150.0, CTCAEGrade.GRADE_4),
    ("PLT-15-UL-G3-AT-25K", AnalyteType.PLATELETS, 25000.0, "/uL", 150000.0, None, 25.0, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    ("PLT-16-UL-G2-AT-50K", AnalyteType.PLATELETS, 50000.0, "/\u03bcL", 150000.0, None, 50.0, "10^9/L", 150.0, CTCAEGrade.GRADE_2),
    ("PLT-17-UL-G1-AT-75K", AnalyteType.PLATELETS, 75000.0, "cells/µL", 150000.0, None, 75.0, "10^9/L", 150.0, CTCAEGrade.GRADE_1),
    ("PLT-18-10E3-UNICODE", AnalyteType.PLATELETS, 45.0, "10³/μL", 150.0, None, 45.0, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    ("PLT-19-MIXED-LLN-UNIT", AnalyteType.PLATELETS, 45000.0, "/µL", 150.0, "10^9/L", 45.0, "10^9/L", 150.0, CTCAEGrade.GRADE_3),
    # --- Neutrophils (canonical 10^9/L; LLN=1.8; G1:<1.8,>=1.5; G2:<1.5,>=1.0; G3:<1.0,>=0.5; G4:<0.5) ---
    ("ANC-01-G4-BELOW-05", AnalyteType.NEUTROPHILS, 0.49, "10^9/L", 1.8, None, 0.49, "10^9/L", 1.8, CTCAEGrade.GRADE_4),
    ("ANC-02-G3-AT-05", AnalyteType.NEUTROPHILS, 0.50, "10^9/L", 1.8, None, 0.5, "10^9/L", 1.8, CTCAEGrade.GRADE_3),
    ("ANC-03-G3-ABOVE-05", AnalyteType.NEUTROPHILS, 0.51, "10^9/L", 1.8, None, 0.51, "10^9/L", 1.8, CTCAEGrade.GRADE_3),
    ("ANC-04-G3-BELOW-10", AnalyteType.NEUTROPHILS, 0.99, "10^9/L", 1.8, None, 0.99, "10^9/L", 1.8, CTCAEGrade.GRADE_3),
    ("ANC-05-G2-AT-10", AnalyteType.NEUTROPHILS, 1.00, "10^9/L", 1.8, None, 1.0, "10^9/L", 1.8, CTCAEGrade.GRADE_2),
    ("ANC-06-G2-BELOW-15", AnalyteType.NEUTROPHILS, 1.49, "10^9/L", 1.8, None, 1.49, "10^9/L", 1.8, CTCAEGrade.GRADE_2),
    ("ANC-07-G1-AT-15", AnalyteType.NEUTROPHILS, 1.50, "10^9/L", 1.8, None, 1.5, "10^9/L", 1.8, CTCAEGrade.GRADE_1),
    ("ANC-08-G1-BELOW-LLN", AnalyteType.NEUTROPHILS, 1.79, "10^9/L", 1.8, None, 1.79, "10^9/L", 1.8, CTCAEGrade.GRADE_1),
    ("ANC-09-NORM-AT-LLN", AnalyteType.NEUTROPHILS, 1.80, "10^9/L", 1.8, None, 1.8, "10^9/L", 1.8, CTCAEGrade.NORMAL),
    ("ANC-10-NORM-ABOVE-LLN", AnalyteType.NEUTROPHILS, 1.81, "10^9/L", 1.8, None, 1.81, "10^9/L", 1.8, CTCAEGrade.NORMAL),
    ("ANC-11-UL-G4-499", AnalyteType.NEUTROPHILS, 499.0, "/µL", 1800.0, None, 0.499, "10^9/L", 1.8, CTCAEGrade.GRADE_4),
    ("ANC-12-UL-G3-500", AnalyteType.NEUTROPHILS, 500.0, "/uL", 1800.0, None, 0.5, "10^9/L", 1.8, CTCAEGrade.GRADE_3),
    ("ANC-13-10E3-G2-12", AnalyteType.NEUTROPHILS, 1.2, "10^3/µL", 1.8, None, 1.2, "10^9/L", 1.8, CTCAEGrade.GRADE_2),
    # --- Lymphocytes (canonical 10^9/L; LLN=1.0; G1:<1.0,>=0.8; G2:<0.8,>=0.5; G3:<0.5,>=0.2; G4:<0.2) ---
    ("LYM-01-G4-BELOW-02", AnalyteType.LYMPHOCYTES, 0.19, "10^9/L", 1.0, None, 0.19, "10^9/L", 1.0, CTCAEGrade.GRADE_4),
    ("LYM-02-G3-AT-02", AnalyteType.LYMPHOCYTES, 0.20, "10^9/L", 1.0, None, 0.2, "10^9/L", 1.0, CTCAEGrade.GRADE_3),
    ("LYM-03-G3-BELOW-05", AnalyteType.LYMPHOCYTES, 0.49, "10^9/L", 1.0, None, 0.49, "10^9/L", 1.0, CTCAEGrade.GRADE_3),
    ("LYM-04-G2-AT-05", AnalyteType.LYMPHOCYTES, 0.50, "10^9/L", 1.0, None, 0.5, "10^9/L", 1.0, CTCAEGrade.GRADE_2),
    ("LYM-05-G2-BELOW-08", AnalyteType.LYMPHOCYTES, 0.79, "10^9/L", 1.0, None, 0.79, "10^9/L", 1.0, CTCAEGrade.GRADE_2),
    ("LYM-06-G1-AT-08", AnalyteType.LYMPHOCYTES, 0.80, "10^9/L", 1.0, None, 0.8, "10^9/L", 1.0, CTCAEGrade.GRADE_1),
    ("LYM-07-G1-BELOW-LLN", AnalyteType.LYMPHOCYTES, 0.99, "10^9/L", 1.0, None, 0.99, "10^9/L", 1.0, CTCAEGrade.GRADE_1),
    ("LYM-08-NORM-AT-LLN", AnalyteType.LYMPHOCYTES, 1.00, "10^9/L", 1.0, None, 1.0, "10^9/L", 1.0, CTCAEGrade.NORMAL),
    ("LYM-09-NORM-ABOVE-LLN", AnalyteType.LYMPHOCYTES, 1.01, "10^9/L", 1.0, None, 1.01, "10^9/L", 1.0, CTCAEGrade.NORMAL),
    ("LYM-10-UL-G4-199", AnalyteType.LYMPHOCYTES, 199.0, "/mm³", 1000.0, None, 0.199, "10^9/L", 1.0, CTCAEGrade.GRADE_4),
    ("LYM-11-UL-G2-500", AnalyteType.LYMPHOCYTES, 500.0, "/uL", 1000.0, None, 0.5, "10^9/L", 1.0, CTCAEGrade.GRADE_2),
    # --- Haemoglobin (canonical g/dL; LLN=12.0; G1:<12.0,>=10.0; G2:<10.0,>=8.0; G3:<8.0; G4 NOT GRADED) ---
    ("HGB-01-G3-VERY-LOW-NO-G4", AnalyteType.HAEMOGLOBIN, 4.5, "g/dL", 12.0, None, 4.5, "g/dL", 12.0, CTCAEGrade.GRADE_3),
    ("HGB-02-G3-BELOW-80", AnalyteType.HAEMOGLOBIN, 7.9, "g/dL", 12.0, None, 7.9, "g/dL", 12.0, CTCAEGrade.GRADE_3),
    ("HGB-03-G2-AT-80", AnalyteType.HAEMOGLOBIN, 8.0, "g/dL", 12.0, None, 8.0, "g/dL", 12.0, CTCAEGrade.GRADE_2),
    ("HGB-04-G2-ABOVE-80", AnalyteType.HAEMOGLOBIN, 8.1, "g/dL", 12.0, None, 8.1, "g/dL", 12.0, CTCAEGrade.GRADE_2),
    ("HGB-05-G2-BELOW-100", AnalyteType.HAEMOGLOBIN, 9.9, "g/dL", 12.0, None, 9.9, "g/dL", 12.0, CTCAEGrade.GRADE_2),
    ("HGB-06-G1-AT-100", AnalyteType.HAEMOGLOBIN, 10.0, "g/dL", 12.0, None, 10.0, "g/dL", 12.0, CTCAEGrade.GRADE_1),
    ("HGB-07-G1-BELOW-LLN", AnalyteType.HAEMOGLOBIN, 11.9, "g/dL", 12.0, None, 11.9, "g/dL", 12.0, CTCAEGrade.GRADE_1),
    ("HGB-08-NORM-AT-LLN", AnalyteType.HAEMOGLOBIN, 12.0, "g/dL", 12.0, None, 12.0, "g/dL", 12.0, CTCAEGrade.NORMAL),
    ("HGB-09-NORM-ABOVE-LLN", AnalyteType.HAEMOGLOBIN, 12.1, "g/dL", 12.0, None, 12.1, "g/dL", 12.0, CTCAEGrade.NORMAL),
    ("HGB-10-GL-G3-79", AnalyteType.HAEMOGLOBIN, 79.0, "g/L", 120.0, None, 7.9, "g/dL", 12.0, CTCAEGrade.GRADE_3),
    ("HGB-11-GL-G2-80", AnalyteType.HAEMOGLOBIN, 80.0, "g/L", 120.0, None, 8.0, "g/dL", 12.0, CTCAEGrade.GRADE_2),
    ("HGB-12-GL-G1-100", AnalyteType.HAEMOGLOBIN, 100.0, "g/L", 120.0, None, 10.0, "g/dL", 12.0, CTCAEGrade.GRADE_1),
    ("HGB-13-GL-NORM-120", AnalyteType.HAEMOGLOBIN, 120.0, "g/l", 12.0, "g/dL", 12.0, "g/dL", 12.0, CTCAEGrade.NORMAL),
]


def test_hand_built_boundary_suite_count_and_all_cases() -> None:
    """Acceptance suite includes >= 40 hand-built boundary/conversion cases with 100% pass rate."""
    assert len(HAND_BUILT_BOUNDARY_CASES) >= 40  # 55 hand-built cases

    for (
        case_id,
        analyte,
        value,
        unit,
        lln,
        lln_unit,
        exp_val_norm,
        exp_unit_norm,
        exp_lln_norm,
        exp_grade,
    ) in HAND_BUILT_BOUNDARY_CASES:
        req = LabGradingRequest(
            analyte=analyte,
            original_value=value,
            original_unit=unit,
            lln=lln,
            lln_unit=lln_unit,
        )
        res = grade_lab(req)

        assert res.analyte == analyte, case_id
        assert res.original_value == value, case_id
        assert res.original_unit == unit, case_id
        assert res.original_lln == lln, case_id
        assert res.value_norm == pytest.approx(exp_val_norm), case_id
        assert res.unit_norm == exp_unit_norm, case_id
        assert res.lln == pytest.approx(exp_lln_norm), case_id
        assert res.grade == exp_grade, f"{case_id}: expected {exp_grade}, got {res.grade}"
        assert res.grade_label == exp_grade.name, case_id
        assert res.grading_status == GradingStatus.GRADED, case_id
        assert res.unit_supported is True, case_id
        assert res.contradictory_lln is False, case_id
        assert res.pending_clarification is False, case_id
        assert res.rule_version == LAB_RULE_VERSION, case_id

        if analyte == AnalyteType.HAEMOGLOBIN and exp_grade == CTCAEGrade.GRADE_3:
            assert "Grade 4 not graded in this sprint" in res.grade_rationale, case_id
            assert res.requires_clinical_review is True, case_id


def test_haemoglobin_never_assigns_grade_4_even_at_zero() -> None:
    """Haemoglobin Grade 4 is explicitly disabled in this sprint, even at 0.0 g/dL."""
    res = grade_lab(
        LabGradingRequest(
            analyte=AnalyteType.HAEMOGLOBIN,
            original_value=0.0,
            original_unit="g/dL",
            lln=12.0,
        )
    )
    assert res.grade == CTCAEGrade.GRADE_3
    assert res.grade != CTCAEGrade.GRADE_4
    assert "Grade 4 not graded in this sprint" in res.grade_rationale
    assert res.requires_clinical_review is True


def test_unit_equivalence_across_ascii_and_unicode_variants() -> None:
    """Clinically identical values across ASCII and Unicode unit variants yield identical outputs."""
    platelet_variants = [
        (45.0, "10^9/L", 150.0),
        (45.0, "× 10⁹/L", 150.0),
        (45.0, "10^3/µL", 150.0),
        (45.0, "10^3/uL", 150.0),
        (45.0, "K/uL", 150.0),
        (45.0, "G/L", 150.0),
        (45000.0, "/µL", 150000.0),
        (45000.0, "/\u03bcL", 150000.0),
        (45000.0, "/uL", 150000.0),
        (45000.0, "/mm3", 150000.0),
    ]
    results = [
        grade_lab({"analyte": "PLATELETS", "original_value": v, "original_unit": u, "lln": lln})
        for v, u, lln in platelet_variants
    ]
    for r in results:
        assert r.value_norm == pytest.approx(45.0)
        assert r.lln == pytest.approx(150.0)
        assert r.unit_norm == "10^9/L"
        assert r.grade == CTCAEGrade.GRADE_3


def test_creatinine_pending_and_incompatible_units() -> None:
    """Creatinine returns PENDING (-2) for recognised units without inventing thresholds."""
    for unit, val, lln in [("µmol/L", 180.0, 60.0), ("umol/L", 220.0, 60.0), ("mg/dL", 2.1, 0.7)]:
        norm = normalise_lab(
            LabNormalisationRequest(
                analyte=AnalyteType.CREATININE,
                original_value=val,
                original_unit=unit,
                original_lln=lln,
            )
        )
        assert norm.unit_supported is True
        assert norm.normalised_value is None
        assert norm.normalised_unit == "PENDING"
        assert norm.conversion_applied is False

        graded = grade_lab({"analyte": "CREATININE", "original_value": val, "original_unit": unit, "lln": lln})
        assert graded.grade == CTCAEGrade.PENDING
        assert int(graded.grade) == -2
        assert graded.pending_clarification is True
        assert graded.grading_status == GradingStatus.PENDING_CLARIFICATION
        assert graded.unit_norm == "PENDING"
        assert graded.requires_clinical_review is True

    # Incompatible unit on Creatinine is still rejected loudly
    bad_creat = grade_lab({"analyte": "CREATININE", "original_value": 100.0, "original_unit": "g/L", "lln": 50.0})
    assert bad_creat.grade == CTCAEGrade.UNKNOWN
    assert bad_creat.unit_supported is False
    assert bad_creat.grading_status == GradingStatus.UNSUPPORTED_UNIT


@pytest.mark.parametrize(
    ("analyte", "bad_unit", "val", "lln"),
    [
        # Critical case-sensitivity guard: mass g/L must NOT convert cell counts (only G/L does)
        (AnalyteType.PLATELETS, "g/L", 45.0, 150.0),
        (AnalyteType.PLATELETS, "mg/dL", 100.0, 150.0),
        (AnalyteType.NEUTROPHILS, "g/dL", 1.2, 1.8),
        (AnalyteType.LYMPHOCYTES, "µmol/L", 0.7, 1.0),
        (AnalyteType.HAEMOGLOBIN, "/µL", 9000.0, 12000.0),
        (AnalyteType.HAEMOGLOBIN, "10^9/L", 9.0, 12.0),
        (AnalyteType.HAEMOGLOBIN, "mmol/L", 7.0, 7.5),
    ],
)
def test_unsupported_or_analyte_incompatible_units_rejected(
    analyte: AnalyteType, bad_unit: str, val: float, lln: float
) -> None:
    """Incompatible or unrecognised units are rejected cleanly without silent conversion."""
    norm = normalise_lab(
        LabNormalisationRequest(analyte=analyte, original_value=val, original_unit=bad_unit, original_lln=lln)
    )
    assert norm.unit_supported is False
    assert norm.normalised_value is None
    assert norm.conversion_applied is False

    graded = grade_lab({"analyte": analyte, "original_value": val, "original_unit": bad_unit, "lln": lln})
    assert graded.grade == CTCAEGrade.UNKNOWN
    assert graded.unit_supported is False
    assert graded.value_norm is None
    assert graded.lln is None
    assert graded.grading_status == GradingStatus.UNSUPPORTED_UNIT


@pytest.mark.parametrize(
    ("analyte", "value", "unit", "lln", "uln"),
    [
        (AnalyteType.PLATELETS, 100.0, "10^9/L", None, None),     # Missing LLN
        (AnalyteType.PLATELETS, 80.0, "10^9/L", 40.0, None),      # LLN < G2 cutoff (75)
        (AnalyteType.PLATELETS, 80.0, "10^9/L", 75.0, None),      # Degenerate LLN == G2 cutoff
        (AnalyteType.NEUTROPHILS, 1.6, "10^9/L", 1.5, None),      # Degenerate LLN == G2 cutoff
        (AnalyteType.LYMPHOCYTES, 0.9, "10^9/L", 0.7, None),      # LLN < G2 cutoff
        (AnalyteType.HAEMOGLOBIN, 11.0, "g/dL", 9.5, None),       # LLN < G2 cutoff
        (AnalyteType.PLATELETS, 200.0, "10^9/L", 150.0, 140.0),   # LLN > ULN
    ],
)
def test_missing_or_contradictory_reference_limits_return_unknown(
    analyte: AnalyteType, value: float, unit: str, lln: float | None, uln: float | None
) -> None:
    """Missing or contradictory reference limits never silently invent grades."""
    res = grade_lab(
        LabGradingRequest(analyte=analyte, original_value=value, original_unit=unit, lln=lln),
        uln=uln,
    )
    assert res.grade == CTCAEGrade.UNKNOWN
    assert int(res.grade) == -1
    assert res.contradictory_lln is True
    assert res.grading_status == GradingStatus.CONTRADICTORY_LLN
    assert res.requires_clinical_review is True


def test_invalid_numerical_values_and_unsupported_analytes_rejected() -> None:
    """Non-finite, negative, boolean, blank-unit, and unknown analytes fail cleanly."""
    bad_payloads = [
        {"analyte": "PLATELETS", "original_value": -1.0, "original_unit": "10^9/L", "lln": 150.0},
        {"analyte": "PLATELETS", "original_value": math.nan, "original_unit": "10^9/L", "lln": 150.0},
        {"analyte": "PLATELETS", "original_value": math.inf, "original_unit": "10^9/L", "lln": 150.0},
        {"analyte": "PLATELETS", "original_value": True, "original_unit": "10^9/L", "lln": 150.0},
        {"analyte": "PLATELETS", "original_value": 100.0, "original_unit": "   ", "lln": 150.0},
        {"analyte": "GLUCOSE", "original_value": 5.5, "original_unit": "mmol/L", "lln": 3.9},
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError):
            grade_lab(payload)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        grade_lab("not a request")  # type: ignore[arg-type]


def test_decimal_precision_on_tricky_binary_float_conversions() -> None:
    """Exact Decimal normalisation prevents 0.1/0.001 IEEE-754 drift at grade cutoffs."""
    # In binary float, 100.0 * 0.1 == 10.0, 29.0 * 0.1 == 2.9000000000000004, 79.0 * 0.1 == 7.9,
    # and 1000.0000001 / ... Ensure exact Decimal boundaries hold cleanly.
    hb_80 = grade_lab({"analyte": "HAEMOGLOBIN", "original_value": 80.0, "original_unit": "g/L", "lln": 120.0})
    assert hb_80.value_norm == 8.0
    assert hb_80.grade == CTCAEGrade.GRADE_2

    anc_1000 = grade_lab({"analyte": "NEUTROPHILS", "original_value": 1000.0, "original_unit": "/µL", "lln": 1800.0})
    assert anc_1000.value_norm == 1.0
    assert anc_1000.grade == CTCAEGrade.GRADE_2

    lym_800 = grade_lab({"analyte": "LYMPHOCYTES", "original_value": 800.0, "original_unit": "/µL", "lln": 1000.0})
    assert lym_800.value_norm == 0.8
    assert lym_800.grade == CTCAEGrade.GRADE_1


def test_batch_grading_and_reconciliation_records_preserve_partial_dates_and_flag_unresolved() -> None:
    """Batch and reconciliation outputs preserve partial dates verbatim and link CIL-* AE terms."""
    batch_inputs = [
        {"analyte": "PLATELETS", "original_value": 20000.0, "original_unit": "/µL", "lln": 150000.0},
        {"analyte": "CREATININE", "original_value": 180.0, "original_unit": "µmol/L", "lln": 60.0},
    ]
    batch_res = grade_labs_batch(batch_inputs)
    assert len(batch_res) == 2
    assert batch_res[0].grade == CTCAEGrade.GRADE_4
    assert batch_res[1].grade == CTCAEGrade.PENDING

    rows = [
        {
            "USUBJID": "RZ-SIM-001-SITE01-0001",
            "LBSEQ": "1",
            "LBTEST": "PLATELETS",
            "LBRESN": 20000.0,
            "LBUNIT": "/µL",
            "LBSTNRLO": 150000.0,
            "LBSTNRHI": 400000.0,
            "LBDTC": "2024-03",  # partial date must NEVER be modified
        },
        {
            "USUBJID": "RZ-SIM-001-SITE01-0002",
            "LBSEQ": "2",
            "LBTEST": "CREATININE",
            "LBRESN": 175.0,
            "LBUNIT": "µmol/L",
            "LBSTNRLO": 60.0,
            "LBSTNRHI": 110.0,
            "LBDTC": "2024-04-02",
        },
        {
            "USUBJID": "RZ-SIM-001-SITE01-0003",
            "LBSEQ": "3",
            "LBTEST": "GLUCOSE",  # unsupported analyte handled gracefully in batch output
            "LBRESN": 5.0,
            "LBUNIT": "mmol/L",
            "LBSTNRLO": 3.9,
            "LBSTNRHI": 5.5,
            "LBDTC": "2024-05-01",
        },
    ]
    recs = prepare_lab_reconciliation_outputs(rows, min_grade=3)
    assert len(recs) == 3

    assert recs[0].lbdtc == "2024-03"
    assert recs[0].is_partial_date is True
    assert recs[0].grade == CTCAEGrade.GRADE_4
    assert recs[0].matching_term_id == ANALYTE_AE_MAPPING[AnalyteType.PLATELETS]["term_id"] == "CIL-AE-001"
    assert recs[0].eligible_for_reconciliation is True
    assert recs[0].is_unresolved is False

    assert recs[1].grade == CTCAEGrade.PENDING
    assert recs[1].grading_status == GradingStatus.PENDING_CLARIFICATION
    assert recs[1].eligible_for_reconciliation is False
    assert recs[1].is_unresolved is True

    assert recs[2].analyte == "GLUCOSE"
    assert recs[2].grade == CTCAEGrade.UNKNOWN
    assert recs[2].grading_status == GradingStatus.INVALID_INPUT
    assert recs[2].eligible_for_reconciliation is False
    assert recs[2].is_unresolved is True


def test_real_engine_matches_proposed_fixture_expectations_and_full_synthetic_lb(repo_root: Path) -> None:
    """Engine matches all 10 proposed fixture grades and identifies all 45 severe synthetic LB rows."""
    fixture_path = repo_root / "ml-proposed-contracts" / "fixtures" / "lab_grading_examples.json"
    with open(fixture_path, "r", encoding="utf-8") as fh:
        examples = json.load(fh)["examples"]

    for ex in examples:
        res = grade_lab(ex["input"])
        exp = ex["expected_output"]
        assert int(res.grade) == exp["grade"]
        assert res.value_norm == exp["value_norm"]
        assert res.unit_norm == exp["unit_norm"]
        assert res.lln == exp["lln"]
        assert res.unit_supported == exp["unit_supported"]
        assert res.contradictory_lln == exp["contradictory_lln"]
        assert res.pending_clarification == exp["pending_clarification"]

    lb_path = repo_root / "data" / "synthetic" / "lb.csv"
    if lb_path.is_file():
        lb_df = pd.read_csv(lb_path, keep_default_na=False)
        graded_df = grade_lb_dataframe(lb_df, min_grade=3)
        assert len(graded_df) == 2400
        # Exact counts independent of ground_truth_metadata input: 45 severe G3+, 5 G2, 480 PENDING Creatinine
        assert int(graded_df["ELIGIBLE_FOR_RECONCILIATION"].sum()) == 45
        assert int((graded_df["CTCAE_GRADE"] == 2).sum()) == 5
        assert int((graded_df["CTCAE_GRADE"] == int(CTCAEGrade.PENDING)).sum()) == 480
        assert int(graded_df["IS_UNRESOLVED"].sum()) == 480

    sample_lb_path = repo_root / "data" / "fixtures" / "sample_lb.csv"
    sample_df = pd.read_csv(sample_lb_path, keep_default_na=False)
    sample_graded = grade_lb_dataframe(sample_lb_df := sample_df, min_grade=3)
    assert len(sample_graded) == len(sample_lb_df)


def test_additional_edge_cases_lln_unit_uln_and_serialization() -> None:
    """Covers unsupported lln_unit/uln_unit, negative batch rows, Creatinine ULN error, and .to_dict()."""
    bad_lln_unit = grade_lab(
        {"analyte": "PLATELETS", "original_value": 100.0, "original_unit": "10^9/L", "lln": 150.0, "lln_unit": "mg/dL"}
    )
    assert bad_lln_unit.grade == CTCAEGrade.UNKNOWN
    assert bad_lln_unit.unit_supported is False
    assert bad_lln_unit.grading_status == GradingStatus.UNSUPPORTED_UNIT

    bad_uln_unit = grade_lab(
        LabGradingRequest(analyte=AnalyteType.HAEMOGLOBIN, original_value=11.0, original_unit="g/dL", lln=12.0),
        uln=17.5,
        uln_unit="/µL",
    )
    assert bad_uln_unit.grade == CTCAEGrade.UNKNOWN
    assert bad_uln_unit.unit_supported is False

    creat_bad_uln = grade_lab(
        LabGradingRequest(analyte=AnalyteType.CREATININE, original_value=90.0, original_unit="µmol/L", lln=60.0),
        uln=50.0,
    )
    assert creat_bad_uln.grade == CTCAEGrade.UNKNOWN
    assert creat_bad_uln.contradictory_lln is True

    # Invalid normalise_lab inputs & serialization
    with pytest.raises(TypeError):
        normalise_lab("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="original_lln"):
        normalise_lab({"analyte": "PLATELETS", "original_value": 100.0, "original_unit": "10^9/L", "lln": 0.0})

    norm_res = normalise_lab({"analyte": "PLATELETS", "original_value": 45000.0, "original_unit": "/µL", "lln": 150000.0})
    assert norm_res.to_dict()["normalised_value"] == 45.0

    # Batch reconciliation handles malformed row values gracefully without raising
    malformed_recs = prepare_lab_reconciliation_outputs(
        [
            {
                "USUBJID": "RZ-SIM-001-SITE01-0099",
                "LBSEQ": "99",
                "LBTEST": "PLATELETS",
                "LBRESN": "not_a_number",
                "LBUNIT": "10^9/L",
                "LBSTNRLO": "150",
                "LBSTNRHI": "bad_uln",
                "LBDTC": "",
            }
        ]
    )
    assert len(malformed_recs) == 1
    assert malformed_recs[0].is_unresolved is True
    assert malformed_recs[0].grading_status == GradingStatus.INVALID_INPUT
    assert malformed_recs[0].to_dict()["lb_seq"] == "99"
