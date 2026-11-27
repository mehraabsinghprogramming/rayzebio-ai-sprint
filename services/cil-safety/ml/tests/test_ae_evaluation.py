"""
Tests for development TRAIN/VALIDATION construction, zero leakage enforcement,
locked-test safeguard preservation, reproducible training, and validation metrics.

Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

import json
from pathlib import Path

from ml.ae_coding.train import run_training_and_validation
from ml.evaluation import (
    SplitType,
    build_ae_development_dataset,
    check_locked_test_readiness,
    validate_split_integrity,
)
from ml.evaluation.ae_dataset import build_ae_holdout_v2_dataset, verify_split_separation, verify_train_val_dictionary_leakage
from ml.terminology import TERM_DICTIONARY


def test_ae_development_dataset_coverage_and_zero_leakage() -> None:
    """TRAIN and VALIDATION cover all 100 terms cleanly with zero leakage or fabricated TEST_LOCKED."""
    tr1, val1, leakage = build_ae_development_dataset(seed=42)
    tr2, val2, _ = build_ae_development_dataset(seed=42)

    # Exact determinism for fixed seed
    assert [r.verbatim for r in tr1] == [r.verbatim for r in tr2]
    assert [r.verbatim for r in val1] == [r.verbatim for r in val2]

    all_ids = {t.term_id for t in TERM_DICTIONARY.terms}
    assert {r.term_id for r in tr1} == all_ids
    assert {r.term_id for r in val1} == all_ids

    # Zero exact/near-duplicate (>= 0.90) leakage between VAL and TRAIN/DICTIONARY
    assert leakage.passed is True
    assert leakage.val_vs_train_leaks == ()
    assert leakage.val_vs_dict_leaks == ()

    # Provenance & zero fabricated human verification
    assert all(r.split == SplitType.TRAIN and r.is_ai_generated and not r.is_human_verified for r in tr1)
    assert all(r.split == SplitType.VALIDATION and r.is_ai_generated and not r.is_human_verified for r in val1)

    # plan.py integrity report passes (with <300 TEST_LOCKED warning only)
    annotation_recs = [r.to_annotation_record() for r in tr1 + val1]
    split_rep = validate_split_integrity(
        annotation_recs,
        dictionary_strings=[s for t in TERM_DICTIONARY.terms for s in t.all_lookup_strings()],
    )
    assert split_rep.passed is True
    assert split_rep.split_counts.get(SplitType.TEST_LOCKED.value, 0) == 0

    # Locked test remains unready until >= 300 hand-labelled verbatims exist
    locked = check_locked_test_readiness(annotation_recs)
    assert locked.passed is False


def test_reproducible_training_pipeline_and_validation_report(
    tmp_path: Path, repo_root: Path
) -> None:
    """Reproducible training produces deterministic metrics, zero safety auto-codes, and matches saved report."""
    out_dir = tmp_path / "model_artifact"
    report_path = tmp_path / "val_report.json"

    summary = run_training_and_validation(
        seed=42,
        artifact_dir=out_dir,
        report_json_path=report_path,
    )
    assert report_path.is_file()
    assert summary["reload_verified"] is True
    assert summary["dataset"]["leakage_check"]["passed"] is True
    assert summary["locked_test_status"]["ready"] is False

    base = summary["baseline_validation"]
    clf = summary["classifier_validation"]
    assert clf["top_1_accuracy"] > base["top_1_accuracy"]
    assert clf["top_3_accuracy"] > base["top_3_accuracy"]
    assert clf["safety_false_auto_coded_count"] == 0
    assert clf["safety_pass_count"] == clf["safety_total_count"]
    assert clf["auto_coded_accuracy"] >= 0.95

    # Day 3 historical report remains preserved cleanly and Day 4 expanded TRAIN lifts/maintains baseline
    tracked_json = repo_root / "docs" / "day3_ae_validation_report.json"
    assert tracked_json.is_file()
    tracked_data = json.loads(tracked_json.read_text(encoding="utf-8"))
    assert tracked_data["classifier_validation"]["top_1_accuracy"] == 0.709
    assert clf["top_1_accuracy"] >= tracked_data["classifier_validation"]["top_1_accuracy"]


def test_day4_holdout_v2_separation_calibration_and_benchmark_summary(repo_root: Path) -> None:
    """DEV_HOLDOUT_V2 covers 200 distinct items (100 classes) with 0 leakage and reproducible Day 4 report."""
    train, val1, rep1 = build_ae_development_dataset(seed=42)
    val2 = build_ae_holdout_v2_dataset()
    rep2 = verify_train_val_dictionary_leakage(train, val2)
    v1_v2 = verify_split_separation(val1, val2)

    all_ids = {t.term_id for t in TERM_DICTIONARY.terms}
    assert len(val2) == 200
    assert {r.term_id for r in val2} == all_ids
    assert rep1.passed is True
    assert rep2.passed is True
    assert len(v1_v2) == 0

    # Strict 0.85 anti-leakage check against TRAIN
    assert len(verify_train_val_dictionary_leakage(train, val1, threshold=0.85).val_vs_train_leaks) == 0
    assert len(verify_train_val_dictionary_leakage(train, val2, threshold=0.85).val_vs_train_leaks) == 0

    day4_json = repo_root / "services" / "cil-safety" / "ml" / "evaluation" / "day4_ae_benchmark_summary.json"
    assert day4_json.is_file()
    summary = json.loads(day4_json.read_text(encoding="utf-8"))
    assert summary["reload_verified"] is True
    assert summary["locked_test_status"]["ready"] is False
    assert summary["locked_test_status"]["locked_test_count"] == 0
    v2_champ = summary["v2_untouched_holdout"]["candidate_e_two_stage_reranker"]
    v2_day3 = summary["v2_untouched_holdout"]["baseline_day3_v03"]
    assert v2_champ["top_1_accuracy"] > v2_day3["top_1_accuracy"]
    assert v2_champ["top_3_accuracy"] > v2_day3["top_3_accuracy"]
    assert v2_champ["safety_false_auto_coded_count"] == 0
    assert v2_champ["top1_ece"] is not None and v2_champ["multiclass_nll"] is not None
