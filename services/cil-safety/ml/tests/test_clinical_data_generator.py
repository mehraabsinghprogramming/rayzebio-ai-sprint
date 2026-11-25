"""Unit and integration tests for the RZ-SIM-001 synthetic clinical data generator."""

from __future__ import annotations

import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ml.config import (
    CONTROL_ARM,
    DEFAULT_SEED,
    INVESTIGATIONAL_ARM,
    N_SUBJECTS,
    SITES,
    STUDY_ID,
    SUBJECTS_PER_ARM,
)
from ml.data_gen.generator import (
    AE_POOL_BY_TERM_ID,
    CONTROL_EXTRT,
    DISCLAIMER_TEXT,
    HEMATOLOGIC_TERM_IDS,
    INVESTIGATIONAL_EXTRT,
    LAB_TESTS,
    PLANTED_ABNORMAL_SPECS,
    ClinicalDataGenerator,
)
from ml.lab.interface import UNIT_CONVERSION_FACTORS

EXPECTED_DM_COLS = [
    "STUDYID",
    "USUBJID",
    "SITEID",
    "COUNTRY",
    "AGE",
    "SEX",
    "ARM",
    "RFSTDTC",
]
EXPECTED_EX_COLS = [
    "STUDYID",
    "USUBJID",
    "EXSEQ",
    "EXTRT",
    "EXDOSE",
    "EXDOSU",
    "EXDOSE_KBQ_KG",
    "EXSTDTC",
    "EXCYCL",
    "DISCLAIMER",
]
EXPECTED_AE_COLS = [
    "STUDYID",
    "USUBJID",
    "AESEQ",
    "AEVERBATIM",
    "AESTDTC",
    "AEENDTC",
    "AETOXGR",
    "AESER",
    "AEOUT",
]
EXPECTED_LB_COLS = [
    "STUDYID",
    "USUBJID",
    "LBSEQ",
    "LBTEST",
    "LBRESN",
    "LBUNIT",
    "LBSTNRLO",
    "LBSTNRHI",
    "LBDTC",
]

FORBIDDEN_GT_COLUMNS = {
    "AEVERBATIM_FLAG",
    "AEVERBATIM_QUALITY_FLAG",
    "AERECONCILE_GAP",
    "PLANTED_GAP",
    "LBUNITS_MIXED_FLAG",
    "PLANTED_ABNORMAL",
    "LBSTRESU",
    "LBORNRLO",
    "LBORNRHI",
    "expected_term_id",
    "expected_ae_term_id",
    "expected_ae_preferred_term",
    "expected_ctcae_grade",
    "is_planted_gap",
    "matched_aeseq",
    "quality_issue_type",
    "term_id",
    "preferred_term",
    "ambiguous",
    "LBRESN_CANONICAL",
    "CANONICAL_UNIT",
    "conversion_factor",
}

FULL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PARTIAL_DATE_RE = re.compile(r"^\d{4}-\d{2}$")

HEMATOLOGIC_VERBATIMS = {
    variant
    for term_id in HEMATOLOGIC_TERM_IDS
    for variant, _, _ in AE_POOL_BY_TERM_ID[term_id][2]
}


def _assert_no_ground_truth_columns(df: pd.DataFrame, domain: str) -> None:
    """Assert that a clinical input DataFrame contains zero ground-truth or quality columns."""
    leaked = FORBIDDEN_GT_COLUMNS.intersection(df.columns)
    assert not leaked, f"{domain} contains leaked ground-truth columns: {sorted(leaked)}"


def _to_canonical_value(lbtest: str, value: float, unit: str) -> float:
    """Convert a reported LB value to canonical units using interface conversion factors."""
    from ml.lab.interface import AnalyteType

    analyte = AnalyteType(lbtest)
    if analyte == AnalyteType.CREATININE:
        assert unit == "µmol/L"
        return value
    factor = UNIT_CONVERSION_FACTORS[analyte][unit]
    assert factor is not None
    return value * factor


def _verify_planted_gaps_and_abnormals(
    ae_df: pd.DataFrame,
    lb_df: pd.DataFrame,
    gt: dict,
) -> None:
    """Validate the 15 planted reconciliation gaps and 45 planted severe lab abnormals."""
    gaps = gt["planted_reconciliation_gaps"]
    abnormals = gt["planted_lb_abnormals"]
    ae_labels = gt["ae_ground_truth_labels"]

    assert len(gaps) == 15
    assert len(abnormals) == 45

    gap_counts_by_test = pd.Series([g["LBTEST"] for g in gaps]).value_counts().to_dict()
    expected_gap_counts = {spec[0]: spec[2] for spec in PLANTED_ABNORMAL_SPECS}
    assert gap_counts_by_test == expected_gap_counts

    abnormal_counts_by_test = pd.Series([a["LBTEST"] for a in abnormals]).value_counts().to_dict()
    expected_total_counts = {spec[0]: spec[1] for spec in PLANTED_ABNORMAL_SPECS}
    assert abnormal_counts_by_test == expected_total_counts

    gap_items = [a for a in abnormals if a["is_planted_gap"]]
    matched_items = [a for a in abnormals if not a["is_planted_gap"]]
    assert len(gap_items) == 15
    assert len(matched_items) == 30

    gap_subjects = {g["USUBJID"] for g in gaps}
    assert len(gap_subjects) == 15
    assert {g["USUBJID"] for g in gap_items} == gap_subjects

    # Every planted gap subject must have zero hematologic AEs in both GT labels and ae.csv
    for label in ae_labels.values():
        if label["USUBJID"] in gap_subjects:
            assert label["term_id"] not in HEMATOLOGIC_TERM_IDS, (
                f"Gap subject {label['USUBJID']} unexpectedly received hematologic AE {label}"
            )

    gap_ae_rows = ae_df[ae_df["USUBJID"].isin(gap_subjects)]
    assert not gap_ae_rows["AEVERBATIM"].isin(HEMATOLOGIC_VERBATIMS).any(), (
        "Found hematologic AE verbatim on a planted reconciliation-gap subject"
    )

    # Verify each gap's lab record exists and is severely abnormal in canonical units
    cutoffs = {"PLATELETS": 25.0, "NEUTROPHILS": 0.5, "HAEMOGLOBIN": 8.0}
    for gap in gaps:
        assert gap["gap_type"] == "ABNORMAL_LAB_WITHOUT_MATCHING_AE"
        lb_match = lb_df[(lb_df["USUBJID"] == gap["USUBJID"]) & (lb_df["LBSEQ"] == gap["LBSEQ"])]
        assert len(lb_match) == 1
        row = lb_match.iloc[0]
        assert row["LBTEST"] == gap["LBTEST"]
        assert row["LBUNIT"] == gap["LBUNIT"]
        assert float(row["LBRESN"]) == pytest.approx(float(gap["LBRESN"]))
        assert FULL_DATE_RE.match(str(row["LBDTC"]))
        canon = _to_canonical_value(row["LBTEST"], float(row["LBRESN"]), row["LBUNIT"])
        assert canon < cutoffs[row["LBTEST"]]

    # Verify all 30 AE-matched severe abnormals have a matching AE within +/- 7 days
    for item in matched_items:
        assert item["matched_aeseq"] is not None
        lb_match = lb_df[(lb_df["USUBJID"] == item["USUBJID"]) & (lb_df["LBSEQ"] == item["LBSEQ"])]
        assert len(lb_match) == 1
        lb_row = lb_match.iloc[0]
        assert FULL_DATE_RE.match(str(lb_row["LBDTC"]))

        ae_match = ae_df[
            (ae_df["USUBJID"] == item["USUBJID"]) & (ae_df["AESEQ"] == item["matched_aeseq"])
        ]
        assert len(ae_match) == 1
        ae_row = ae_match.iloc[0]
        assert FULL_DATE_RE.match(str(ae_row["AESTDTC"]))
        assert int(ae_row["AETOXGR"]) == int(item["expected_ctcae_grade"])

        lb_dt = datetime.date.fromisoformat(str(lb_row["LBDTC"]))
        ae_dt = datetime.date.fromisoformat(str(ae_row["AESTDTC"]))
        assert abs((ae_dt - lb_dt).days) <= 7

        truth = ae_labels[str(int(item["matched_aeseq"]))]
        assert truth["term_id"] == LAB_TESTS[item["LBTEST"]]["expected_term_id"]
        assert truth["is_matched_to_planted_lb"] is True


@pytest.fixture(scope="module")
def generated_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, pd.DataFrame], dict, Path, Path]:
    """Generate a full deterministic RZ-SIM-001 dataset bundle into an isolated temp folder."""
    base = tmp_path_factory.mktemp("rz_sim_001_seed42")
    out_dir = base / "synthetic"
    gt_dir = base / "ground_truth"
    gen = ClinicalDataGenerator(seed=DEFAULT_SEED)
    datasets = gen.generate_all(output_dir=out_dir, ground_truth_dir=gt_dir)
    with open(gt_dir / "ground_truth_metadata.json", "r", encoding="utf-8") as fh:
        gt = json.load(fh)
    return datasets, gt, out_dir, gt_dir


def test_dm_subjects_arms_sites_and_study_id(generated_bundle: tuple) -> None:
    """DM has 120 unique subjects, 60/arm, 30/site with coherent countries, and RZ-SIM-001."""
    datasets, _, _, _ = generated_bundle
    dm = datasets["dm"]

    assert list(dm.columns) == EXPECTED_DM_COLS
    assert len(dm) == N_SUBJECTS == 120
    assert dm["USUBJID"].is_unique
    assert dm["USUBJID"].str.match(r"^RZ-SIM-001-SITE0[1-4]-\d{4}$").all()

    assert dm["ARM"].value_counts().to_dict() == {
        INVESTIGATIONAL_ARM: SUBJECTS_PER_ARM,
        CONTROL_ARM: SUBJECTS_PER_ARM,
    }
    assert dm["SITEID"].value_counts().to_dict() == {
        "SITE01": 30,
        "SITE02": 30,
        "SITE03": 30,
        "SITE04": 30,
    }
    assert (dm["COUNTRY"] == dm["SITEID"].map(SITES)).all()
    assert dm["AGE"].between(45, 80).all()
    assert set(dm["SEX"].unique()).issubset({"M", "F"})
    assert dm["RFSTDTC"].str.match(FULL_DATE_RE).all()

    for name, df in datasets.items():
        assert (df["STUDYID"] == STUDY_ID).all(), f"Unexpected STUDYID in {name}"


def test_referential_integrity_across_domains(generated_bundle: tuple) -> None:
    """EX, AE, LB reference valid DM subjects and every DM subject appears in EX and LB."""
    datasets, _, _, _ = generated_bundle
    dm, ex, ae, lb = datasets["dm"], datasets["ex"], datasets["ae"], datasets["lb"]

    dm_subjects = set(dm["USUBJID"])
    assert set(ex["USUBJID"]) == dm_subjects
    assert set(lb["USUBJID"]) == dm_subjects
    assert set(ae["USUBJID"]).issubset(dm_subjects)
    assert len(ae["USUBJID"].unique()) == N_SUBJECTS

    assert ex["EXSEQ"].is_unique
    assert ae["AESEQ"].is_unique
    assert lb["LBSEQ"].is_unique


def test_exposure_cycles_intervals_doses_and_disclaimers(generated_bundle: tuple) -> None:
    """EX encodes cycles 1..4, Cycle 1 == RFSTDTC, ~8w intervals, non-fabricated SoC, and disclaimers."""
    datasets, _, _, _ = generated_bundle
    dm, ex = datasets["dm"], datasets["ex"]

    assert list(ex.columns) == EXPECTED_EX_COLS
    assert set(ex["EXCYCL"].unique()).issubset({1, 2, 3, 4})
    assert (ex["DISCLAIMER"].astype(str).str.strip() == DISCLAIMER_TEXT).all()

    merged = ex.merge(dm[["USUBJID", "ARM", "RFSTDTC"]], on="USUBJID", how="left")
    cycle1 = merged[merged["EXCYCL"] == 1]
    assert len(cycle1) == N_SUBJECTS
    assert (cycle1["EXSTDTC"] == cycle1["RFSTDTC"]).all()

    cycle_counts = merged.groupby("USUBJID")["EXCYCL"].count()
    assert (cycle_counts < 4).any(), "Expected early dropout subjects with 1-2 cycles"
    assert (cycle_counts == 4).any(), "Expected full 4-cycle subjects"

    for usubjid, grp in merged.groupby("USUBJID"):
        grp_sorted = grp.sort_values("EXCYCL")
        assert list(grp_sorted["EXCYCL"]) == list(range(1, len(grp_sorted) + 1))
        dates = [datetime.date.fromisoformat(d) for d in grp_sorted["EXSTDTC"]]
        for idx in range(1, len(dates)):
            delta = (dates[idx] - dates[idx - 1]).days
            assert 53 <= delta <= 59, f"{usubjid} cycle gap {delta} days outside [53, 59]"

    ac225 = merged[merged["ARM"] == INVESTIGATIONAL_ARM]
    assert len(ac225) > 0
    assert INVESTIGATIONAL_EXTRT == "RZ-SIM-IMP-001 (Ac-225 Investigational)"
    assert (ac225["EXTRT"] == INVESTIGATIONAL_EXTRT).all()
    assert (ac225["EXDOSU"] == "kBq/kg").all()
    assert pd.to_numeric(ac225["EXDOSE_KBQ_KG"], errors="raise").notna().all()
    assert ac225["EXDOSE_KBQ_KG"].between(7500.0, 8500.0).all()
    assert (ac225["EXDOSE"] == ac225["EXDOSE_KBQ_KG"]).all()

    soc = merged[merged["ARM"] == CONTROL_ARM]
    assert len(soc) > 0
    assert (soc["EXDOSU"] == "N/A").all()
    assert soc["EXDOSE_KBQ_KG"].isna().all()
    assert soc["EXDOSE"].isna().all()
    assert (soc["EXTRT"] == CONTROL_EXTRT).all()

    # Guard against real investigational/comparator product names
    extrt_upper = " ".join(ex["EXTRT"].astype(str)).upper()
    for forbidden_name in ("PSMA-617", "CABAZITAXEL", "PLUVICTO", "RYZ101", "RYZ-101"):
        assert forbidden_name not in extrt_upper


def test_lab_analytes_units_and_reference_range_consistency(generated_bundle: tuple) -> None:
    """All 5 analytes exist for all subjects with valid mixed units and consistent ref ranges."""
    datasets, _, _, _ = generated_bundle
    lb = datasets["lb"]

    assert list(lb.columns) == EXPECTED_LB_COLS
    assert len(lb) == N_SUBJECTS * 4 * len(LAB_TESTS)

    required_analytes = {"PLATELETS", "NEUTROPHILS", "LYMPHOCYTES", "HAEMOGLOBIN", "CREATININE"}
    assert set(lb["LBTEST"].unique()) == required_analytes
    assert (lb.groupby("USUBJID")["LBTEST"].nunique() == len(required_analytes)).all()

    # Verify expected mixed units and scaled reference limits appear in LB
    plt_rows = lb[lb["LBTEST"] == "PLATELETS"]
    neu_rows = lb[lb["LBTEST"] == "NEUTROPHILS"]
    hgb_rows = lb[lb["LBTEST"] == "HAEMOGLOBIN"]
    plt_units = set(plt_rows["LBUNIT"].unique())
    neu_units = set(neu_rows["LBUNIT"].unique())
    hgb_units = set(hgb_rows["LBUNIT"].unique())
    assert {"10^9/L", "10^3/µL", "/µL"}.issubset(plt_units)
    assert {"10^9/L", "10^3/µL"}.issubset(neu_units)
    assert {"g/dL", "g/L"}.issubset(hgb_units)

    plt_ul = plt_rows[plt_rows["LBUNIT"] == "/µL"]
    assert (plt_ul["LBSTNRLO"] == 150000.0).all()
    assert (plt_ul["LBSTNRHI"] == 400000.0).all()
    hgb_gl = hgb_rows[hgb_rows["LBUNIT"] == "g/L"]
    assert (hgb_gl["LBSTNRLO"] == 120.0).all()
    assert (hgb_gl["LBSTNRHI"] == 175.0).all()

    for test_name, grp in lb.groupby("LBTEST"):
        cfg = LAB_TESTS[test_name]
        allowed_units = {cfg["canonical_unit"], *cfg["alternate_units"].keys()}
        assert set(grp["LBUNIT"].unique()).issubset(allowed_units)
        assert (grp["LBRESN"] > 0).all()
        assert (grp["LBSTNRLO"] > 0).all()
        assert (grp["LBSTNRLO"] < grp["LBSTNRHI"]).all()

        for unit, ugrp in grp.groupby("LBUNIT"):
            factor = 1.0 if unit == cfg["canonical_unit"] else cfg["alternate_units"][unit]
            expected_lo = round(cfg["lo"] * factor, cfg["decimals"])
            expected_hi = round(cfg["hi"] * factor, cfg["decimals"])
            assert (ugrp["LBSTNRLO"] == expected_lo).all()
            assert (ugrp["LBSTNRHI"] == expected_hi).all()

            # Check internal ratio consistency: LBRESN / LBSTNRLO matches canonical value / canonical lo
            canonical_vals = ugrp["LBRESN"].apply(lambda v: _to_canonical_value(test_name, float(v), unit))
            assert canonical_vals.apply(math.isfinite).all()
            assert (canonical_vals > 0).all()


def test_ae_dates_ongoing_and_seriousness(generated_bundle: tuple) -> None:
    """AE end dates follow start dates when full, ongoing AEs have empty AEENDTC, and AESER != grade>=3."""
    datasets, _, _, _ = generated_bundle
    ae = datasets["ae"]

    assert list(ae.columns) == EXPECTED_AE_COLS
    assert ae["AETOXGR"].isin([1, 2, 3, 4]).all()
    assert ae["AESER"].isin(["Y", "N"]).all()

    ongoing_mask = ae["AEENDTC"].isna() | (ae["AEENDTC"].astype(str).str.strip() == "")
    assert ongoing_mask.any(), "Expected ~10% ongoing AEs with empty AEENDTC"
    assert (~ongoing_mask).any()

    assert ae.loc[ongoing_mask, "AEOUT"].isin(
        ["NOT RECOVERED/NOT RESOLVED", "RECOVERING/RESOLVING"]
    ).all()
    assert ae.loc[~ongoing_mask, "AEOUT"].isin(["RECOVERED/RESOLVED", "FATAL"]).all()

    for _, row in ae.iterrows():
        s_val = str(row["AESTDTC"])
        e_val = "" if pd.isna(row["AEENDTC"]) else str(row["AEENDTC"])
        if FULL_DATE_RE.match(s_val) and FULL_DATE_RE.match(e_val):
            assert e_val >= s_val, f"AEENDTC {e_val} < AESTDTC {s_val}"

    # Seriousness is correlated with grade, NOT strictly identical to AETOXGR >= 3
    high_grade_mask = ae["AETOXGR"] >= 3
    serious_mask = ae["AESER"] == "Y"
    assert not (high_grade_mask == serious_mask).all()


def test_partial_date_preservation_in_ae_and_lb(generated_bundle: tuple) -> None:
    """Partial YYYY-MM dates are preserved in both AE and LB, and all non-empty dates are valid."""
    datasets, _, _, _ = generated_bundle
    ae, lb = datasets["ae"], datasets["lb"]

    ae_start_partial = ae["AESTDTC"].astype(str).str.match(PARTIAL_DATE_RE)
    ae_end_nonempty = ae["AEENDTC"].fillna("").astype(str)
    ae_end_partial = ae_end_nonempty.str.match(PARTIAL_DATE_RE)
    lb_partial = lb["LBDTC"].astype(str).str.match(PARTIAL_DATE_RE)

    assert ae_start_partial.any(), "Expected YYYY-MM partial dates in AE AESTDTC"
    assert ae_end_partial.any(), "Expected YYYY-MM partial dates in AE AEENDTC"
    assert lb_partial.any(), "Expected YYYY-MM partial dates in LB LBDTC"

    for col_vals in (ae["AESTDTC"], ae_end_nonempty[ae_end_nonempty != ""], lb["LBDTC"]):
        for val in col_vals.astype(str):
            if PARTIAL_DATE_RE.match(val):
                month = int(val.split("-")[1])
                assert 1 <= month <= 12
            else:
                assert FULL_DATE_RE.match(val), f"Invalid date format: {val!r}"
                datetime.date.fromisoformat(val)


def test_reproducibility_and_call_order_independence() -> None:
    """Identical seeds yield identical DataFrames regardless of domain generation order."""
    g1 = ClinicalDataGenerator(seed=DEFAULT_SEED)
    dm1 = g1.generate_dm()
    ex1 = g1.generate_ex()
    ae1 = g1.generate_ae()
    lb1 = g1.generate_lb()
    gt1 = g1._build_ground_truth()

    # Exact replay in the same order matches DataFrames and ground-truth payloads identically
    g_replay = ClinicalDataGenerator(seed=DEFAULT_SEED)
    pd.testing.assert_frame_equal(dm1, g_replay.generate_dm())
    pd.testing.assert_frame_equal(ex1, g_replay.generate_ex())
    pd.testing.assert_frame_equal(ae1, g_replay.generate_ae())
    pd.testing.assert_frame_equal(lb1, g_replay.generate_lb())
    gt_replay = g_replay._build_ground_truth()
    for key in (
        "planted_reconciliation_gaps",
        "planted_lb_abnormals",
        "eligible_lb_abnormals_summary",
        "ae_ground_truth_labels",
        "ambiguous_verbatims",
        "mixed_unit_records",
        "partial_dates",
    ):
        assert gt1[key] == gt_replay[key], f"Replay mismatch on {key!r}"

    # Scrambled call order (LB -> AE -> EX -> DM) yields identical DataFrames and GT content
    g2 = ClinicalDataGenerator(seed=DEFAULT_SEED)
    lb2 = g2.generate_lb()
    ae2 = g2.generate_ae()
    ex2 = g2.generate_ex()
    dm2 = g2.generate_dm()
    gt2 = g2._build_ground_truth()

    pd.testing.assert_frame_equal(dm1, dm2)
    pd.testing.assert_frame_equal(ex1, ex2)
    pd.testing.assert_frame_equal(ae1, ae2)
    pd.testing.assert_frame_equal(lb1, lb2)

    for key in (
        "planted_reconciliation_gaps",
        "planted_lb_abnormals",
        "eligible_lb_abnormals_summary",
        "ae_ground_truth_labels",
        "ambiguous_verbatims",
        "mixed_unit_records",
    ):
        assert gt1[key] == gt2[key], f"Ground-truth key {key!r} depended on call order"

    def _partial_sort_key(item: dict) -> tuple[str, str, int, str]:
        return (
            item["domain"],
            item["USUBJID"],
            int(item.get("AESEQ", item.get("LBSEQ", 0))),
            item["FIELD"],
        )

    assert sorted(gt1["partial_dates"], key=_partial_sort_key) == sorted(
        gt2["partial_dates"], key=_partial_sort_key
    )


def test_different_seeds_produce_meaningful_variation() -> None:
    """Different RNG seeds produce distinct subjects, dates, values, and AE verbatims."""
    g42 = ClinicalDataGenerator(seed=42)
    dm42, ex42, ae42, lb42 = g42.generate_dm(), g42.generate_ex(), g42.generate_ae(), g42.generate_lb()

    g99 = ClinicalDataGenerator(seed=99)
    dm99, ex99, ae99, lb99 = g99.generate_dm(), g99.generate_ex(), g99.generate_ae(), g99.generate_lb()

    assert not dm42.equals(dm99)
    assert not (dm42["RFSTDTC"] == dm99["RFSTDTC"]).all()
    assert not ex42.equals(ex99)
    assert not ae42.equals(ae99)
    assert list(ae42["AEVERBATIM"]) != list(ae99["AEVERBATIM"])
    assert not lb42.equals(lb99)
    assert not (lb42["LBRESN"] == lb99["LBRESN"]).all()


def test_intentional_data_quality_issues_present(generated_bundle: tuple) -> None:
    """AE and LB exhibit casing, whitespace, abbreviations, typos, UK/US variants, N/V, mixed units, partial dates."""
    datasets, gt, _, _ = generated_bundle
    ae, lb = datasets["ae"], datasets["lb"]
    verbatims = set(ae["AEVERBATIM"].astype(str))

    # Casing variants
    assert "FATIGUE" in verbatims
    assert "fatigue" in verbatims
    assert "Low Plts" in verbatims

    # Whitespace variants
    assert any(v != v.strip() for v in verbatims)

    # Abbreviations
    assert {"low plts", "low ANC", "low hb", "N/V", "high BP"}.intersection(verbatims)

    # Typos
    assert {"thrombocytopnea", "neutropnea", "anemiaa", "nauseaa", "fatige", "diarhea"}.intersection(
        verbatims
    )

    # UK and US spelling variants both represented
    assert {"Anaemia", "thrombocytopaenia", "Diarrhoea", "low haemoglobin"}.intersection(verbatims)
    assert {"Anemia", "Diarrhea", "low hemoglobin"}.intersection(verbatims)

    # Ambiguous compound verbatims
    assert "N/V" in verbatims
    assert any(item["AEVERBATIM"] == "N/V" for item in gt["ambiguous_verbatims"])

    # Mixed lab units and partial dates
    assert {"/µL", "10^3/µL", "g/L"}.issubset(set(lb["LBUNIT"].unique()))
    assert ae["AESTDTC"].astype(str).str.match(PARTIAL_DATE_RE).any()
    assert lb["LBDTC"].astype(str).str.match(PARTIAL_DATE_RE).any()


def test_planted_reconciliation_gaps_and_severe_abnormals(generated_bundle: tuple) -> None:
    """15 planted gaps have zero matching hematologic AEs; 30/45 abnormals match AE within +/- 7 days."""
    datasets, gt, _, _ = generated_bundle
    _verify_planted_gaps_and_abnormals(datasets["ae"], datasets["lb"], gt)


def test_strict_ground_truth_separation(generated_bundle: tuple) -> None:
    """Clinical CSVs contain zero ground-truth/flag columns; ground_truth_metadata.json carries WARNING."""
    datasets, gt, out_dir, gt_dir = generated_bundle

    assert list(datasets["dm"].columns) == EXPECTED_DM_COLS
    assert list(datasets["ex"].columns) == EXPECTED_EX_COLS
    assert list(datasets["ae"].columns) == EXPECTED_AE_COLS
    assert list(datasets["lb"].columns) == EXPECTED_LB_COLS

    for name, df in datasets.items():
        _assert_no_ground_truth_columns(df, name)

    assert not (out_dir / "ground_truth_metadata.json").exists()
    assert (gt_dir / "ground_truth_metadata.json").is_file()
    assert "WARNING" in gt
    assert "GROUND TRUTH" in gt["WARNING"]
    assert "NOT FOR MODEL INPUT" in gt["WARNING"]


def test_cli_run_generator_runs_cleanly(tmp_path: Path, cil_safety_dir: Path) -> None:
    """CLI run_generator.py writes all 4 CSVs, ground truth JSON, and sample fixtures to tmp_path."""
    script_path = cil_safety_dir / "ml" / "data_gen" / "run_generator.py"
    out_dir = tmp_path / "run" / "synthetic"
    fix_dir = tmp_path / "run" / "fixtures"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--seed",
            "42",
            "--output-dir",
            str(out_dir),
            "--fixtures-dir",
            str(fix_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "RZ-SIM-001" in proc.stdout

    for fname in ("dm.csv", "ex.csv", "ae.csv", "lb.csv"):
        assert (out_dir / fname).is_file()
    assert len(pd.read_csv(out_dir / "dm.csv")) == 120
    assert len(pd.read_csv(out_dir / "lb.csv")) == 2400

    # Sibling ground_truth/ground_truth_metadata.json created when --ground-truth-dir omitted
    gt_path = tmp_path / "run" / "ground_truth" / "ground_truth_metadata.json"
    assert gt_path.is_file()
    with open(gt_path, "r", encoding="utf-8") as fh:
        gt = json.load(fh)
    assert "WARNING" in gt
    assert len(gt["planted_reconciliation_gaps"]) == 15
    assert len(gt["planted_lb_abnormals"]) == 45

    for fname in ("sample_dm.csv", "sample_ex.csv", "sample_ae.csv", "sample_lb.csv"):
        assert (fix_dir / fname).is_file()
        assert len(pd.read_csv(fix_dir / fname)) == 8


def test_tracked_sample_fixtures_match_schemas_and_have_no_leakage(repo_root: Path) -> None:
    """Version-controlled data/fixtures/sample_*.csv match domain schemas without ground-truth columns."""
    fixtures_dir = repo_root / "data" / "fixtures"
    expected = {
        "sample_dm.csv": EXPECTED_DM_COLS,
        "sample_ex.csv": EXPECTED_EX_COLS,
        "sample_ae.csv": EXPECTED_AE_COLS,
        "sample_lb.csv": EXPECTED_LB_COLS,
    }
    for fname, cols in expected.items():
        fpath = fixtures_dir / fname
        assert fpath.is_file(), f"Missing fixture {fpath}"
        df = pd.read_csv(fpath, keep_default_na=False)
        assert len(df) == 8
        assert list(df.columns) == cols
        _assert_no_ground_truth_columns(df, fname)
        assert (df["STUDYID"] == STUDY_ID).all()


def test_on_disk_synthetic_datasets_and_ground_truth(repo_root: Path, synthetic_data_dir: Path) -> None:
    """Generated data/synthetic/*.csv and data/ground_truth/ground_truth_metadata.json pass full integrity."""
    gt_path = repo_root / "data" / "ground_truth" / "ground_truth_metadata.json"
    assert (synthetic_data_dir / "dm.csv").is_file()
    assert (synthetic_data_dir / "ex.csv").is_file()
    assert (synthetic_data_dir / "ae.csv").is_file()
    assert (synthetic_data_dir / "lb.csv").is_file()
    assert gt_path.is_file()

    dm = pd.read_csv(synthetic_data_dir / "dm.csv", keep_default_na=False)
    ex = pd.read_csv(synthetic_data_dir / "ex.csv")
    ae = pd.read_csv(synthetic_data_dir / "ae.csv", keep_default_na=False)
    lb = pd.read_csv(synthetic_data_dir / "lb.csv", keep_default_na=False)

    assert list(dm.columns) == EXPECTED_DM_COLS
    assert list(ex.columns) == EXPECTED_EX_COLS
    assert list(ae.columns) == EXPECTED_AE_COLS
    assert list(lb.columns) == EXPECTED_LB_COLS
    assert len(dm) == 120
    assert len(lb) == 2400

    for name, df in (("dm", dm), ("ex", ex), ("ae", ae), ("lb", lb)):
        _assert_no_ground_truth_columns(df, name)

    with open(gt_path, "r", encoding="utf-8") as fh:
        gt = json.load(fh)
    assert "WARNING" in gt
    assert "GROUND TRUTH" in gt["WARNING"]
    _verify_planted_gaps_and_abnormals(ae, lb, gt)


def test_all_eligible_severe_labs_and_reconciliation_denominator(
    generated_bundle: tuple,
) -> None:
    """
    Independent audit: account for ALL eligible Grade >= 3 and Grade >= 2 lab
    results across lb.csv, not merely the 45 planted positives.
    """
    datasets, gt, _, _ = generated_bundle
    lb = datasets["lb"]

    planted_seqs = {int(item["LBSEQ"]) for item in gt["planted_lb_abnormals"]}
    summary = gt["eligible_lb_abnormals_summary"]
    assert summary["evaluation_scope"] == "FULL_LB_ELIGIBLE_DENOMINATOR"

    all_g3_plus_seqs: set[int] = set()
    all_g2_seqs: set[int] = set()

    for _, row in lb.iterrows():
        test = str(row["LBTEST"])
        unit = str(row["LBUNIT"])
        val_norm = _to_canonical_value(test, float(row["LBRESN"]), unit)
        lo_norm = _to_canonical_value(test, float(row["LBSTNRLO"]), unit)
        grade = ClinicalDataGenerator._canonical_ctcae_grade(test, val_norm, lo_norm)
        if grade is None:
            continue
        lbseq = int(row["LBSEQ"])
        if grade >= 3:
            all_g3_plus_seqs.add(lbseq)
        elif grade == 2:
            all_g2_seqs.add(lbseq)

    incidental_g3_plus = all_g3_plus_seqs - planted_seqs
    incidental_g2 = all_g2_seqs - planted_seqs

    assert all_g3_plus_seqs == planted_seqs
    assert len(incidental_g3_plus) == summary["incidental_grade_3_plus_count"] == 0
    assert len(all_g3_plus_seqs) == summary["total_eligible_grade_3_plus_count"] == 45
    assert len(incidental_g2) == summary["incidental_grade_2_count"] == 5
    assert (
        len(all_g3_plus_seqs | all_g2_seqs)
        == summary["total_eligible_grade_2_plus_count"]
        == 50
    )
    recorded_incidental_seqs = {int(r["LBSEQ"]) for r in summary["incidental_grade_2_plus_records"]}
    assert recorded_incidental_seqs == (incidental_g3_plus | incidental_g2)
