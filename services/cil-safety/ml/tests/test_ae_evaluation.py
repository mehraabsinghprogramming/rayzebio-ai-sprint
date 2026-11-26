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

    # Tracked validation JSON matches deterministic re-run metrics
    tracked_json = repo_root / "docs" / "day3_ae_validation_report.json"
    assert tracked_json.is_file()
    tracked_data = json.loads(tracked_json.read_text(encoding="utf-8"))
    assert tracked_data["classifier_validation"]["top_1_accuracy"] == clf["top_1_accuracy"]
    assert tracked_data["classifier_validation"]["top_3_accuracy"] == clf["top_3_accuracy"]
    assert (
        tracked_data["classifier_validation"]["selected_threshold"]
        == clf["selected_threshold"]
    )
