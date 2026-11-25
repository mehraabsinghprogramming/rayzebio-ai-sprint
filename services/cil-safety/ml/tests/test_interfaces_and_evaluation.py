"""Unit and contract-fixture tests for config, AE/lab interfaces, preprocessing, and evaluation plan."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from ml.ae_coding.interface import (
    AECodingRequest,
    AECodingResponse,
    AECodingResult,
    ReviewStatus,
    ServiceEnvelope,
    validate_request,
)
from ml.config import (
    AUTO_CODE_THRESHOLD,
    CONTROL_ARM,
    DEFAULT_SEED,
    INVESTIGATIONAL_ARM,
    N_SUBJECTS,
    REVIEW_THRESHOLD,
    SITES,
    STUDY_ID,
    SUBJECTS_PER_ARM,
    StudyConfig,
)
from ml.evaluation.plan import (
    MIN_TEST_SET_SIZE,
    AnnotationRecord,
    ReconciliationEvalCriteria,
    SplitType,
    check_locked_test_readiness,
    detect_near_duplicates,
    validate_split_integrity,
)
from ml.lab.interface import (
    CANONICAL_UNITS,
    CREATININE_THRESHOLDS,
    HAEMOGLOBIN_THRESHOLDS,
    UNIT_CONVERSION_FACTORS,
    AnalyteType,
    CTCAEGrade,
    LabGradeResult,
    LabGradingRequest,
    LabNormalisationRequest,
    validate_lab_request,
)
from ml.preprocessing import normalize_verbatim
from ml.terminology import TERM_DICTIONARY

CIL_TERM_ID_RE = re.compile(r"^CIL-[A-Z]{2}-\d{3}$")
MEDDRA_8_DIGIT_RE = re.compile(r"^\d{8}$")


# ---------------------------------------------------------------------------
# StudyConfig Pydantic v2 validation
# ---------------------------------------------------------------------------


def test_study_config_defaults_and_threshold_validation(study_config: StudyConfig) -> None:
    """StudyConfig exposes valid defaults and rejects invalid threshold ordering or bounds."""
    assert study_config.study_id == STUDY_ID == "RZ-SIM-001"
    assert study_config.seed == DEFAULT_SEED == 42
    assert study_config.n_subjects == N_SUBJECTS == 120
    assert study_config.subjects_per_arm == SUBJECTS_PER_ARM == 60
    assert study_config.sites == SITES
    assert study_config.investigational_arm == INVESTIGATIONAL_ARM
    assert study_config.control_arm == CONTROL_ARM
    assert study_config.auto_code_threshold == AUTO_CODE_THRESHOLD == 0.80
    assert study_config.review_threshold == REVIEW_THRESHOLD == 0.60

    # Equal boundary is permitted
    equal_cfg = StudyConfig(auto_code_threshold=0.75, review_threshold=0.75)
    assert equal_cfg.review_threshold == equal_cfg.auto_code_threshold == 0.75

    # review_threshold > auto_code_threshold must fail
    with pytest.raises(PydanticValidationError, match="review_threshold"):
        StudyConfig(auto_code_threshold=0.70, review_threshold=0.85)

    # Out-of-bounds thresholds and subject counts must fail
    with pytest.raises(PydanticValidationError):
        StudyConfig(auto_code_threshold=1.1)
    with pytest.raises(PydanticValidationError):
        StudyConfig(review_threshold=-0.1)
    with pytest.raises(PydanticValidationError):
        StudyConfig(n_subjects=0)


# ---------------------------------------------------------------------------
# Proposed AE coding fixtures & validation
# ---------------------------------------------------------------------------


def test_ae_coding_examples_fixture_validation(repo_root: Path) -> None:
    """All ae_coding_examples.json entries validate cleanly and reference real CIL-* dictionary terms."""
    fixture_path = repo_root / "ml-proposed-contracts" / "fixtures" / "ae_coding_examples.json"
    assert fixture_path.is_file()

    with open(fixture_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    assert "PROPOSED" in payload["disclaimer"]
    assert "ILLUSTRATIVE" in payload["disclaimer"]
    assert "MedDRA" not in payload["disclaimer"]
    examples = payload["examples"]
    assert len(examples) == 5

    statuses_seen: set[ReviewStatus] = set()
    for ex in examples:
        req = AECodingRequest.model_validate(ex["input"])
        res = AECodingResult.model_validate(ex["expected_output"])
        env = ServiceEnvelope.model_validate(ex["envelope"])

        assert validate_request(req) == []
        assert env.success is True
        assert env.error is None
        assert env.data == ex["expected_output"]
        assert res.ae_seq == req.ae_seq
        assert res.usubjid == req.usubjid
        assert res.verbatim == req.verbatim
        assert res.verbatim_normalized == normalize_verbatim(req.verbatim)

        # Verify wrap_in_envelope produces a valid ServiceEnvelope payload
        wrapped = AECodingResult.wrap_in_envelope(
            res,
            request_id=env.meta.request_id,
            latency_ms=env.meta.latency_ms,
        )
        ServiceEnvelope.model_validate(wrapped)
        statuses_seen.add(res.review_status)

        if res.top_1_term_id is not None:
            assert CIL_TERM_ID_RE.match(res.top_1_term_id)
            assert not MEDDRA_8_DIGIT_RE.match(res.top_1_term_id)
            assert TERM_DICTIONARY.get_by_id(res.top_1_term_id) is not None

        for cand in res.top_candidates:
            assert CIL_TERM_ID_RE.match(cand.term_id), f"Invalid term_id format: {cand.term_id}"
            assert not MEDDRA_8_DIGIT_RE.match(cand.term_id)
            dict_term = TERM_DICTIONARY.get_by_id(cand.term_id)
            assert dict_term is not None, f"{cand.term_id} missing from TERM_DICTIONARY"
            assert cand.preferred_term == dict_term.preferred_term
            assert cand.soc == dict_term.soc

    assert {ReviewStatus.AUTO_CODED, ReviewStatus.REVIEW_REQUIRED, ReviewStatus.AMBIGUOUS}.issubset(
        statuses_seen
    )
    ambiguous_examples = [
        ex for ex in examples if ex["expected_output"]["review_status"] == ReviewStatus.AMBIGUOUS.value
    ]
    assert len(ambiguous_examples) == 1
    assert ambiguous_examples[0]["input"]["verbatim"] == "N/V"
    assert ambiguous_examples[0]["expected_output"]["is_ambiguous"] is True
    assert ambiguous_examples[0]["expected_output"]["top_1_term_id"] is None


def test_validate_request_positive_and_negative() -> None:
    """validate_request accepts valid requests and returns structured error codes for invalid inputs."""
    valid_req = AECodingRequest(
        verbatim="Thrombocytopenia",
        ae_seq="AE001",
        usubjid="RZ-SIM-001-SITE01-0001",
    )
    assert validate_request(valid_req) == []
    assert validate_request(valid_req.model_dump()) == []
    assert AECodingResponse(result=None, errors=[]).is_valid is True

    # Dict negative cases
    blank_errors = validate_request(
        {"verbatim": "   ", "ae_seq": "", "usubjid": " ", "study_id": ""}
    )
    blank_codes = {e.code for e in blank_errors}
    assert {"VERBATIM_EMPTY", "AE_SEQ_EMPTY", "USUBJID_EMPTY", "STUDY_ID_EMPTY"} == blank_codes
    assert AECodingResponse(result=None, errors=blank_errors).is_valid is False

    too_long_errors = validate_request(
        {
            "verbatim": "x" * 1001,
            "ae_seq": "AE002",
            "usubjid": "RZ-SIM-001-SITE01-0001",
        }
    )
    assert [e.code for e in too_long_errors] == ["VERBATIM_TOO_LONG"]

    # Unvalidated model_construct negative cases
    unvalidated = AECodingRequest.model_construct(
        verbatim="x" * 1005,
        ae_seq="   ",
        usubjid="",
        study_id=" ",
    )
    unval_codes = {e.code for e in validate_request(unvalidated)}
    assert {"VERBATIM_TOO_LONG", "AE_SEQ_EMPTY", "USUBJID_EMPTY", "STUDY_ID_EMPTY"} == unval_codes


# ---------------------------------------------------------------------------
# Proposed Lab grading fixtures & validation
# ---------------------------------------------------------------------------


def test_lab_grading_examples_fixture_validation(repo_root: Path) -> None:
    """All lab_grading_examples.json examples validate cleanly including mixed units, PENDING, and UNKNOWN."""
    fixture_path = repo_root / "ml-proposed-contracts" / "fixtures" / "lab_grading_examples.json"
    assert fixture_path.is_file()

    with open(fixture_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    assert "PROPOSED" in payload["disclaimer"]
    assert "ILLUSTRATIVE" in payload["disclaimer"]
    examples = payload["examples"]
    assert len(examples) == 10

    parsed_pairs: list[tuple[LabGradingRequest, LabGradeResult]] = []
    for ex in examples:
        req = LabGradingRequest.model_validate(ex["input"])
        res = LabGradeResult.model_validate(ex["expected_output"])
        assert validate_lab_request(req) == []
        assert res.grade_label == res.grade.name
        parsed_pairs.append((req, res))

    # Grades 0..4 covered for Platelets
    plt_grades = {res.grade for req, res in parsed_pairs if req.analyte == AnalyteType.PLATELETS}
    assert {
        CTCAEGrade.NORMAL,
        CTCAEGrade.GRADE_1,
        CTCAEGrade.GRADE_2,
        CTCAEGrade.GRADE_3,
        CTCAEGrade.GRADE_4,
        CTCAEGrade.UNKNOWN,
    }.issubset(plt_grades)

    # Mixed-unit /uL platelets -> 45.0 x 10^9/L Grade 3
    plt_ul = next(
        (req, res)
        for req, res in parsed_pairs
        if req.analyte == AnalyteType.PLATELETS and req.original_unit == "/µL"
    )
    assert plt_ul[1].value_norm == pytest.approx(45.0)
    assert plt_ul[1].lln == pytest.approx(150.0)
    assert plt_ul[1].unit_norm == "10^9/L"
    assert plt_ul[1].grade == CTCAEGrade.GRADE_3
    assert plt_ul[1].unit_supported is True

    # Mixed-unit g/L haemoglobin -> 7.5 g/dL Grade 3 (Grade 4 explicitly None)
    hgb_gl = next(
        (req, res)
        for req, res in parsed_pairs
        if req.analyte == AnalyteType.HAEMOGLOBIN and req.original_unit == "g/L"
    )
    assert hgb_gl[1].value_norm == pytest.approx(7.5)
    assert hgb_gl[1].lln == pytest.approx(12.0)
    assert hgb_gl[1].unit_norm == "g/dL"
    assert hgb_gl[1].grade == CTCAEGrade.GRADE_3
    assert HAEMOGLOBIN_THRESHOLDS["GRADE_4"] is None

    # Creatinine PENDING (-2)
    creat = next((req, res) for req, res in parsed_pairs if req.analyte == AnalyteType.CREATININE)
    assert creat[1].grade == CTCAEGrade.PENDING
    assert int(creat[1].grade) == -2
    assert creat[1].pending_clarification is True
    assert creat[1].unit_norm == "PENDING"
    assert CREATININE_THRESHOLDS == {}
    assert CANONICAL_UNITS[AnalyteType.CREATININE] == "PENDING"

    # Unsupported unit -> UNKNOWN (-1), unit_supported=False
    unsupported = next((req, res) for req, res in parsed_pairs if not res.unit_supported)
    assert unsupported[1].grade == CTCAEGrade.UNKNOWN
    assert int(unsupported[1].grade) == -1
    assert unsupported[1].value_norm is None

    # Contradictory LLN -> UNKNOWN (-1), contradictory_lln=True
    contradictory = next((req, res) for req, res in parsed_pairs if res.contradictory_lln)
    assert contradictory[1].grade == CTCAEGrade.UNKNOWN
    assert int(contradictory[1].grade) == -1

    # Check UNIT_CONVERSION_FACTORS consistency
    assert UNIT_CONVERSION_FACTORS[AnalyteType.PLATELETS]["/µL"] == pytest.approx(0.001)
    assert UNIT_CONVERSION_FACTORS[AnalyteType.PLATELETS]["10^3/µL"] == pytest.approx(1.0)
    assert UNIT_CONVERSION_FACTORS[AnalyteType.HAEMOGLOBIN]["g/L"] == pytest.approx(0.1)


def test_lab_grade_result_populates_grade_label_and_validate_lab_request_negative() -> None:
    """LabGradeResult populates grade_label automatically and validate_lab_request catches bad inputs."""
    auto_labeled = LabGradeResult(
        analyte=AnalyteType.NEUTROPHILS,
        value_norm=0.4,
        unit_norm="10^9/L",
        lln=1.8,
        grade=CTCAEGrade.GRADE_4,
        grade_rationale="ANC < 0.5 x 10^9/L",
    )
    assert auto_labeled.grade_label == "GRADE_4"

    # Valid normalisation request
    norm_req = LabNormalisationRequest(
        analyte=AnalyteType.PLATELETS,
        original_value=45000.0,
        original_unit="/µL",
        original_lln=150000.0,
    )
    assert validate_lab_request(norm_req) == []

    # Invalid dict requests
    bad_dict_errs = validate_lab_request(
        {
            "analyte": "GLUCOSE_INVALID",
            "original_value": -5.0,
            "original_unit": "   ",
            "lln": 0.0,
        }
    )
    assert len(bad_dict_errs) >= 3

    nan_dict_errs = validate_lab_request(
        {
            "analyte": "PLATELETS",
            "original_value": math.nan,
            "original_unit": "10^9/L",
        }
    )
    assert len(nan_dict_errs) == 1

    # Unvalidated model_construct checks
    bad_model = LabGradingRequest.model_construct(
        analyte="INVALID_ANALYTE",
        original_value=True,
        original_unit="  ",
        lln=-10.0,
    )
    codes = {e.code for e in validate_lab_request(bad_model)}
    assert {
        "LAB_ANALYTE_INVALID",
        "LAB_VALUE_INVALID",
        "LAB_UNIT_EMPTY",
        "LAB_LLN_INVALID",
    } == codes

    # Non-finite LLN on model_construct
    inf_lln = LabGradingRequest.model_construct(
        analyte=AnalyteType.PLATELETS,
        original_value=100.0,
        original_unit="10^9/L",
        lln=math.inf,
    )
    assert [e.code for e in validate_lab_request(inf_lln)] == ["LAB_LLN_INVALID"]


# ---------------------------------------------------------------------------
# Preprocessing: normalize_verbatim
# ---------------------------------------------------------------------------


def test_normalize_verbatim_positive_and_type_errors() -> None:
    """normalize_verbatim strips, lowercases, collapses spaces, and rejects non-str inputs."""
    assert normalize_verbatim("  Thrombocytopenia  ") == "thrombocytopenia"
    assert normalize_verbatim("FATIGUE") == "fatigue"
    assert normalize_verbatim("  low    platelet   count ") == "low platelet count"
    assert normalize_verbatim("N/V") == "n/v"
    assert normalize_verbatim("") == ""

    for bad_input in (None, 42, 3.14, ["nausea"], {"verbatim": "nausea"}):
        with pytest.raises(TypeError, match="expects str"):
            normalize_verbatim(bad_input)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evaluation & Leakage Prevention (evaluation/plan.py)
# ---------------------------------------------------------------------------


def _make_record(
    verbatim: str,
    split: SplitType,
    *,
    gold_term_id: str | None = "CIL-AE-001",
    is_ai_generated: bool = False,
    is_human_verified: bool = True,
) -> AnnotationRecord:
    """Helper to construct an AnnotationRecord concisely for leakage tests."""
    return AnnotationRecord(
        verbatim=verbatim,
        annotator_id="annotator-01",
        gold_term_id=gold_term_id,
        gold_preferred_term="Thrombocytopenia" if gold_term_id else None,
        split=split,
        is_ai_generated=is_ai_generated,
        is_human_verified=is_human_verified,
    )


def test_detect_near_duplicates_catches_exact_and_near_duplicates() -> None:
    """detect_near_duplicates flags exact and >=0.90 RapidFuzz matches while ignoring unrelated terms."""
    pairs = detect_near_duplicates(
        [
            "  Nausea  ",
            "nausea",
            "thrombocytopenia",
            "thrombocytopaenia",
            "Bone pain",
        ]
    )
    pair_indices = {(p.index_a, p.index_b): p for p in pairs}

    assert (0, 1) in pair_indices
    assert pair_indices[(0, 1)].is_exact is True
    assert pair_indices[(0, 1)].similarity == 1.0

    assert (2, 3) in pair_indices
    assert pair_indices[(2, 3)].is_exact is False
    assert pair_indices[(2, 3)].similarity >= 0.90

    # Bone pain must not match anything else
    assert all(4 not in (p.index_a, p.index_b) for p in pairs)

    with pytest.raises(ValueError, match="threshold"):
        detect_near_duplicates(["a", "b"], threshold=1.2)


def test_validate_split_integrity_catches_all_leakage_and_unverified_cases() -> None:
    """validate_split_integrity detects train/test overlap, dictionary/test leaks, and unverified AI labels."""
    # 1. Clean disjoint split passes
    clean_records = [
        _make_record("low plts", SplitType.TRAIN),
        _make_record("tiredness", SplitType.VALIDATION, gold_term_id="CIL-GE-001"),
        _make_record("metallic taste", SplitType.TEST_LOCKED, gold_term_id="CIL-NS-005"),
    ]
    clean_report = validate_split_integrity(
        clean_records,
        dictionary_strings=["Thrombocytopenia", "Fatigue", "Nausea"],
    )
    assert clean_report.passed is True
    assert clean_report.train_val_test_leaks == []
    assert clean_report.dictionary_leaks == []
    assert clean_report.unverified_test_records == []
    assert clean_report.errors == []
    assert len(clean_report.warnings) == 1  # < 300 TEST_LOCKED warning

    # 2. Train/Val vs TEST_LOCKED near-duplicate leakage fails
    train_leak_records = [
        _make_record("thrombocytopenia", SplitType.TRAIN),
        _make_record("thrombocytopaenia", SplitType.TEST_LOCKED),
    ]
    train_leak_report = validate_split_integrity(train_leak_records)
    assert train_leak_report.passed is False
    assert len(train_leak_report.train_val_test_leaks) == 1
    assert train_leak_report.train_val_test_leaks[0].source_split == "TRAIN"

    # 3. Dictionary vs TEST_LOCKED leakage fails
    dict_leak_records = [
        _make_record("Diarrhoea", SplitType.TEST_LOCKED, gold_term_id="CIL-GI-004"),
    ]
    dict_leak_report = validate_split_integrity(
        dict_leak_records,
        dictionary_strings=["diarrhea"],
    )
    assert dict_leak_report.passed is False
    assert len(dict_leak_report.dictionary_leaks) == 1
    assert dict_leak_report.dictionary_leaks[0].source_split == "DICTIONARY"

    # 4. Unverified AI label in TEST_LOCKED fails
    unverified_ai_records = [
        _make_record(
            "tingling in fingers",
            SplitType.TEST_LOCKED,
            gold_term_id="CIL-NS-001",
            is_ai_generated=True,
            is_human_verified=False,
        )
    ]
    ai_report = validate_split_integrity(unverified_ai_records)
    assert ai_report.passed is False
    assert len(ai_report.unverified_test_records) == 1
    assert any("not human-verified" in err for err in ai_report.errors)

    # 4b. Even if marked human-verified, is_ai_generated=True in TEST_LOCKED must fail
    ai_disguised_records = [
        _make_record(
            "tingling in fingers",
            SplitType.TEST_LOCKED,
            gold_term_id="CIL-NS-001",
            is_ai_generated=True,
            is_human_verified=True,
        )
    ]
    ai_disguised_report = validate_split_integrity(ai_disguised_records)
    assert ai_disguised_report.passed is False
    assert len(ai_disguised_report.ai_generated_test_records) == 1
    assert any("is_ai_generated=True" in err for err in ai_disguised_report.errors)

    # 5. Missing gold_term_id on verified TEST_LOCKED record fails
    missing_gold = [
        _make_record(
            "aching joints",
            SplitType.TEST_LOCKED,
            gold_term_id=None,
            is_ai_generated=False,
            is_human_verified=True,
        )
    ]
    missing_report = validate_split_integrity(missing_gold)
    assert missing_report.passed is False
    assert len(missing_report.unverified_test_records) == 1


def test_locked_test_readiness_and_reconciliation_eval_criteria() -> None:
    """check_locked_test_readiness enforces >=300 independent records; ReconciliationEvalCriteria documents full denominator."""
    small_clean = [
        _make_record(f"synthetic hand label {i}", SplitType.TEST_LOCKED, gold_term_id="CIL-AE-001")
        for i in range(10)
    ]
    too_small = check_locked_test_readiness(small_clean)
    assert too_small.passed is False
    assert any(str(MIN_TEST_SET_SIZE) in err for err in too_small.errors)

    full_clean = [
        _make_record(f"unique clinical note {i:04d}", SplitType.TEST_LOCKED, gold_term_id="CIL-AE-001")
        for i in range(MIN_TEST_SET_SIZE)
    ]
    ready = check_locked_test_readiness(full_clean, dictionary_strings=["Thrombocytopenia", "Nausea"])
    assert ready.passed is True
    assert ready.split_counts[SplitType.TEST_LOCKED.value] == MIN_TEST_SET_SIZE
    assert ready.errors == []

    criteria = ReconciliationEvalCriteria()
    assert "Tanmay" in criteria.engine_owner
    assert "Mehraab" in criteria.eval_owner
    assert criteria.evaluate_full_lb_denominator is True
    assert criteria.primary_min_ctcae_grade == 3
    assert criteria.sensitivity_min_ctcae_grade == 2
    assert "CREATININE" in criteria.excluded_pending_analytes


def test_annotation_template_csv_parses_cleanly(cil_safety_dir: Path) -> None:
    """annotation_template.csv parses into AnnotationRecord with all rows AWAITING_ANNOTATION and unverified."""
    csv_path = cil_safety_dir / "ml" / "evaluation" / "annotation_template.csv"
    assert csv_path.is_file()

    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    assert len(rows) == 10
    records: list[AnnotationRecord] = []
    for row in rows:
        rec = AnnotationRecord(
            verbatim=row["verbatim"],
            annotator_id=row["annotator_id"],
            gold_term_id=row["gold_term_id"] or None,
            gold_preferred_term=row["gold_preferred_term"] or None,
            split=SplitType(row["split"]),
            is_ai_generated=row["is_ai_generated"].strip().lower() == "true",
            is_human_verified=row["is_human_verified"].strip().lower() == "true",
            annotation_date=row["annotation_date"] or None,
            ambiguous=row["ambiguous"].strip().lower() == "true",
            ambiguity_note=row["ambiguity_note"] or None,
        )
        assert rec.split == SplitType.AWAITING_ANNOTATION
        assert rec.is_human_verified is False
        assert rec.is_ai_generated is False
        assert rec.gold_term_id is None
        records.append(rec)

    nv_recs = [r for r in records if r.verbatim == "N/V"]
    assert len(nv_recs) == 1
    assert nv_recs[0].ambiguous is True
    assert nv_recs[0].ambiguity_note is not None and nv_recs[0].ambiguity_note.strip() != ""
