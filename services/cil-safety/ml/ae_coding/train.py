"""
Reproducible training, validation comparison, threshold selection, and safe
model persistence pipeline for AE coding.

Author: Mehraab Singh (ML Owner)

Usage:
    PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/ae_coding/train.py --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Optional

# Ensure services/cil-safety is importable when executed directly as a script
_ML_PKG_PARENT = str(Path(__file__).resolve().parents[2])
if _ML_PKG_PARENT not in sys.path:
    sys.path.insert(0, _ML_PKG_PARENT)

from ml.config import DEFAULT_SEED
from ml.evaluation.ae_dataset import (
    SAFETY_VALIDATION_CASES,
    build_ae_development_dataset,
)
from ml.evaluation.ae_eval import (
    ModelValidationSummary,
    evaluate_coder_on_validation,
)
from ml.evaluation.plan import check_locked_test_readiness

from ml.ae_coding.baseline import RapidFuzzAECoder, ScorerName
from ml.ae_coding.classifier import DEFAULT_ARTIFACT_DIR, FeatureMode, TfidfLogRegAECoder


def run_training_and_validation(
    *,
    seed: int = DEFAULT_SEED,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    report_json_path: Optional[Path] = None,
    baseline_scorer: ScorerName = "token_set_ratio",
    feature_mode: FeatureMode = "char",
    char_ngram_range: tuple[int, int] = (3, 5),
    C: float = 8.0,
    class_weight: Optional[str] = "balanced",
    calibrate_temperature: bool = True,
    min_cosine_ood: float = 0.08,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """
    Reproducibly build datasets, compare RapidFuzz vs TF-IDF+LogReg on
    VALIDATION only, select threshold, persist safe JSON+NPZ model artifact,
    and verify round-trip reload equivalence.
    """
    train_records, val_records, leakage_report = build_ae_development_dataset(seed=seed)
    if not leakage_report.passed:
        raise RuntimeError(
            f"Data leakage detected before training: "
            f"val_vs_train={len(leakage_report.val_vs_train_leaks)}, "
            f"val_vs_dict={len(leakage_report.val_vs_dict_leaks)}"
        )

    # Confirm locked test remains empty & unfabricated
    locked_status = check_locked_test_readiness([])

    x_train = [r.verbatim for r in train_records]
    y_train = [r.term_id for r in train_records]
    g_train = [r.group_id for r in train_records]

    # 1. RapidFuzz baseline
    baseline = RapidFuzzAECoder(scorer=baseline_scorer)
    baseline_summary: ModelValidationSummary = evaluate_coder_on_validation(
        baseline,
        model_name=f"RapidFuzz ({baseline_scorer})",
        val_records=val_records,
        n_train=len(train_records),
    )

    # 2. Supervised TF-IDF + LogisticRegression candidate
    classifier = TfidfLogRegAECoder(
        feature_mode=feature_mode,
        char_ngram_range=char_ngram_range,
        max_char_features=12000,
        max_word_features=4000,
        C=C,
        class_weight=class_weight,  # type: ignore[arg-type]
        random_state=seed,
        calibrate_temperature=calibrate_temperature,
        min_cosine_ood=min_cosine_ood,
    )
    classifier.fit(x_train, y_train, groups=g_train)

    clf_summary: ModelValidationSummary = evaluate_coder_on_validation(
        classifier,
        model_name="TF-IDF + Logistic Regression",
        val_records=val_records,
        n_train=len(train_records),
    )

    # Set validated threshold onto persisted classifier artifact
    classifier.auto_code_threshold = clf_summary.selected_threshold

    reload_verified = False
    artifact_files: dict[str, int] = {}
    if save_artifact:
        saved_dir = classifier.save(
            artifact_dir,
            extra_metadata={
                "validation_summary": {
                    "n_train": len(train_records),
                    "n_val_in_domain": len(val_records),
                    "n_val_safety_slice": len(SAFETY_VALIDATION_CASES),
                    "top_1_accuracy": clf_summary.top_1_accuracy,
                    "top_3_accuracy": clf_summary.top_3_accuracy,
                    "macro_f1": clf_summary.macro_f1,
                    "weighted_f1": clf_summary.weighted_f1,
                    "selected_threshold": clf_summary.selected_threshold,
                    "auto_coding_coverage": clf_summary.auto_coding_coverage,
                    "auto_coded_accuracy": clf_summary.auto_coded_accuracy,
                    "incorrect_auto_coded_count": clf_summary.incorrect_auto_coded_count,
                }
            },
        )
        reloaded = TfidfLogRegAECoder.load(saved_dir)
        sample_reqs = [
            {"verbatim": r.verbatim, "ae_seq": f"CHK-{i:03d}", "usubjid": "RZ-SIM-001-CHK"}
            for i, r in enumerate(val_records[:25], 1)
        ]
        res_before = classifier.code_batch(sample_reqs)
        res_after = reloaded.code_batch(sample_reqs)
        for b, a in zip(res_before, res_after):
            if (
                b.top_1_term_id != a.top_1_term_id
                or b.review_status != a.review_status
                or abs(b.top_1_confidence - a.top_1_confidence) > 1e-4
            ):
                raise RuntimeError("Reloaded model predictions diverged from in-memory model.")
        reload_verified = True
        artifact_files = {
            p.name: p.stat().st_size for p in sorted(saved_dir.iterdir()) if p.is_file()
        }

    selected_model = (
        "TF-IDF + Logistic Regression"
        if clf_summary.top_1_accuracy >= baseline_summary.top_1_accuracy
        else baseline_summary.model_name
    )

    payload: dict[str, Any] = {
        "evaluation_scope": "DEVELOPMENT_VALIDATION_ONLY (NOT FINAL TEST_LOCKED)",
        "seed": seed,
        "locked_test_status": {
            "ready": locked_status.passed,
            "locked_test_count": locked_status.split_counts.get("TEST_LOCKED", 0),
            "pending_reason": "Awaiting >= 300 genuinely hand-labelled non-AI evaluation verbatims.",
        },
        "dataset": {
            "n_train": len(train_records),
            "n_val_in_domain": len(val_records),
            "n_val_safety_slice": len(SAFETY_VALIDATION_CASES),
            "n_classes": len(set(y_train)),
            "leakage_check": {
                "passed": leakage_report.passed,
                "val_vs_train_leaks": len(leakage_report.val_vs_train_leaks),
                "val_vs_dict_leaks": len(leakage_report.val_vs_dict_leaks),
                "threshold": leakage_report.threshold,
            },
        },
        "selected_model": selected_model,
        "reload_verified": reload_verified,
        "artifact_dir": str(artifact_dir) if save_artifact else None,
        "artifact_files_bytes": artifact_files,
        "classifier_metadata": classifier.training_metadata,
        "baseline_validation": baseline_summary.to_dict(),
        "classifier_validation": clf_summary.to_dict(),
    }

    if report_json_path is not None:
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train and validate RayzeBio CIL AE classifier.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Destination directory for safe JSON+NPZ model weights and manifest.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional output path to write detailed JSON validation report.",
    )
    args = parser.parse_args(argv)

    summary = run_training_and_validation(
        seed=args.seed,
        artifact_dir=args.artifact_dir,
        report_json_path=args.report_json,
    )
    print(
        json.dumps(
            {
                "selected_model": summary["selected_model"],
                "dataset": summary["dataset"],
                "reload_verified": summary["reload_verified"],
                "artifact_files_bytes": summary["artifact_files_bytes"],
                "baseline_top1": summary["baseline_validation"]["top_1_accuracy"],
                "baseline_top3": summary["baseline_validation"]["top_3_accuracy"],
                "classifier_top1": summary["classifier_validation"]["top_1_accuracy"],
                "classifier_top3": summary["classifier_validation"]["top_3_accuracy"],
                "classifier_macro_f1": summary["classifier_validation"]["macro_f1"],
                "selected_threshold": summary["classifier_validation"]["selected_threshold"],
                "auto_coding_coverage": summary["classifier_validation"]["auto_coding_coverage"],
                "auto_coded_accuracy": summary["classifier_validation"]["auto_coded_accuracy"],
                "incorrect_auto_coded_count": summary["classifier_validation"]["incorrect_auto_coded_count"],
                "safety_pass": f"{summary['classifier_validation']['safety_pass_count']}/{summary['classifier_validation']['safety_total_count']}",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
