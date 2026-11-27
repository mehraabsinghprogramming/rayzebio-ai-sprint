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
    build_ae_holdout_v2_dataset,
    verify_split_separation,
    verify_train_val_dictionary_leakage,
)
from ml.evaluation.ae_eval import (
    ModelValidationSummary,
    evaluate_coder_on_validation,
)
from ml.evaluation.plan import check_locked_test_readiness

from ml.ae_coding.baseline import RapidFuzzAECoder, ScorerName
from ml.ae_coding.classifier import DEFAULT_ARTIFACT_DIR, FeatureMode, TfidfLogRegAECoder
from ml.ae_coding.coder import AECoder
from ml.ae_coding.hybrid import DEFAULT_HYBRID_ARTIFACT_DIR, HybridRerankerAECoder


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


def run_day4_optimization_and_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    hybrid_artifact_dir: Path = DEFAULT_HYBRID_ARTIFACT_DIR,
    baseline_v03_dir: Path = DEFAULT_ARTIFACT_DIR.parent / "ae_tfidf_logreg_v03_baseline",
    report_json_path: Optional[Path] = None,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete Day 4 candidate suite cleanly:
    1. Verify 0 leakage across DICTIONARY, TRAIN, DEV_BENCHMARK_V1, and DEV_HOLDOUT_V2.
    2. Train & evaluate Candidates A-E strictly on DEV_BENCHMARK_V1 for selection/thresholding.
    3. Freeze Champion (`HybridRerankerAECoder`, two-stage) to JSON+NPZ with SHA-256 + reload verification.
    4. Run read-only evaluation on secondary filtered-disjoint DEV_HOLDOUT_V2 (not causally independent, since it participated in TRAIN deduplication filtering).
    """
    train_records, val1_records, rep1 = build_ae_development_dataset(seed=seed)
    val2_records = build_ae_holdout_v2_dataset()
    rep2 = verify_train_val_dictionary_leakage(train_records, val2_records)
    v1_v2_leaks = verify_split_separation(val1_records, val2_records)

    if not rep1.passed or not rep2.passed or len(v1_v2_leaks) > 0:
        raise RuntimeError("Dataset leakage verification failed across development splits.")

    locked_status = check_locked_test_readiness([])
    x_train = [r.verbatim for r in train_records]
    y_train = [r.term_id for r in train_records]
    g_train = [r.group_id for r in train_records]

    # Instantiate / fit Baselines + Candidates A..E cleanly
    baseline_rf = RapidFuzzAECoder(scorer="token_set_ratio")
    v03_dir = baseline_v03_dir if baseline_v03_dir.is_dir() else DEFAULT_ARTIFACT_DIR
    baseline_v03 = AECoder(backend="tfidf_logreg", artifact_dir=v03_dir)

    cand_a = TfidfLogRegAECoder(
        feature_mode="char",
        char_ngram_range=(2, 5),
        max_char_features=25000,
        C=8.0,
        class_weight="balanced",
        random_state=seed,
        temperature_bounds=(0.65, 5.0),
        model_version="CIL-AE-CAND-A-CHAR25-v0.4",
    ).fit(x_train, y_train, groups=g_train)

    cand_b = TfidfLogRegAECoder(
        feature_mode="union",
        char_ngram_range=(2, 5),
        word_ngram_range=(1, 2),
        max_char_features=25000,
        max_word_features=10000,
        char_weight=1.0,
        word_weight=0.85,
        C=5.0,
        class_weight=None,
        random_state=seed,
        temperature_bounds=(0.65, 5.0),
        model_version="CIL-AE-CAND-B-UNION-v0.4",
    ).fit(x_train, y_train, groups=g_train)

    cand_d = TfidfLogRegAECoder(
        feature_mode="union",
        char_ngram_range=(2, 5),
        word_ngram_range=(1, 2),
        max_char_features=25000,
        max_word_features=10000,
        char_weight=1.0,
        word_weight=0.85,
        svd_components=180,
        C=8.0,
        class_weight=None,
        random_state=seed,
        temperature_bounds=(0.65, 5.0),
        model_version="CIL-AE-CAND-D-SVD180-v0.4",
    ).fit(x_train, y_train, groups=g_train)

    cand_c = HybridRerankerAECoder(
        two_stage_shortlist=False,
        temperature_bounds=(0.85, 3.0),
        random_state=seed,
        model_version="CIL-AE-CAND-C-ENSEMBLE-v0.4",
    ).fit(x_train, y_train, groups=g_train)

    # Candidate E shares fitted Stage-1 experts & adds Two-Stage Shortlist Reranking
    cand_e = HybridRerankerAECoder(
        two_stage_shortlist=True,
        shortlist_k=15,
        rerank_lex_bonus=0.08,
        temperature_bounds=(0.85, 3.0),
        random_state=seed,
        model_version="CIL-AE-HYBRID-v0.4-DEMO",
    ).fit(x_train, y_train, groups=g_train)

    candidates: list[tuple[str, Any]] = [
        ("baseline_rapidfuzz", baseline_rf),
        ("baseline_day3_v03", baseline_v03),
        ("candidate_a_char_tfidf_lr", cand_a),
        ("candidate_b_union_word_char_lr", cand_b),
        ("candidate_d_dense_svd180_lr", cand_d),
        ("candidate_c_simplex_ensemble", cand_c),
        ("candidate_e_two_stage_reranker", cand_e),
    ]

    v1_results: dict[str, dict[str, Any]] = {}
    for key, model in candidates:
        s1 = evaluate_coder_on_validation(
            model,
            model_name=key,
            val_records=val1_records,
            n_train=len(train_records),
            min_auto_accuracy_target=0.97,
        )
        v1_results[key] = s1.to_dict()

    # Freeze Champion threshold strictly from DEV_BENCHMARK_V1 sweep
    champion_thresh = float(v1_results["candidate_e_two_stage_reranker"]["selected_threshold"])
    cand_e.auto_code_threshold = champion_thresh
    cand_c.auto_code_threshold = float(v1_results["candidate_c_simplex_ensemble"]["selected_threshold"])

    reload_verified = False
    artifact_files: dict[str, int] = {}
    if save_artifact:
        e_v1 = v1_results["candidate_e_two_stage_reranker"]
        saved_dir = cand_e.save(
            hybrid_artifact_dir,
            extra_metadata={
                "validation_summary_v1": {
                    "n_train": len(train_records),
                    "n_val_v1": len(val1_records),
                    "n_val_v2": len(val2_records),
                    "n_safety_slice": len(SAFETY_VALIDATION_CASES),
                    "top_1_accuracy": e_v1["top_1_accuracy"],
                    "top_3_accuracy": e_v1["top_3_accuracy"],
                    "macro_f1": e_v1["macro_f1"],
                    "selected_threshold": champion_thresh,
                    "auto_coding_coverage": e_v1["auto_coding_coverage"],
                    "auto_coded_accuracy": e_v1["auto_coded_accuracy"],
                    "incorrect_auto_coded_count": e_v1["incorrect_auto_coded_count"],
                    "top1_ece": e_v1["top1_ece"],
                    "multiclass_nll": e_v1["multiclass_nll"],
                    "multiclass_brier": e_v1["multiclass_brier"],
                }
            },
        )
        reloaded = HybridRerankerAECoder.load(saved_dir)
        chk_reqs = [
            {"verbatim": r.verbatim, "ae_seq": f"CHK-{i:03d}", "usubjid": "RZ-SIM-001-CHK"}
            for i, r in enumerate(val1_records[:25], 1)
        ]
        for b, a in zip(cand_e.code_batch(chk_reqs), reloaded.code_batch(chk_reqs)):
            if (
                b.top_1_term_id != a.top_1_term_id
                or b.review_status != a.review_status
                or abs(b.top_1_confidence - a.top_1_confidence) > 1e-4
            ):
                raise RuntimeError("Reloaded Day 4 HybridRerankerAECoder diverged from in-memory model.")
        reload_verified = True
        artifact_files = {p.name: p.stat().st_size for p in sorted(saved_dir.iterdir()) if p.is_file()}

    # Secondary filtered-disjoint development check on DEV_HOLDOUT_V2 using V1-frozen thresholds
    # (Legacy JSON key "v2_untouched_holdout" retained for summary schema compatibility;
    #  not causally independent because V2 participated in TRAIN deduplication filtering.)
    v2_results: dict[str, dict[str, Any]] = {}
    for key, model in candidates:
        fixed_t = (
            float(v1_results[key]["selected_threshold"])
            if key not in ("baseline_rapidfuzz", "baseline_day3_v03")
            else None
        )
        s2 = evaluate_coder_on_validation(
            model,
            model_name=key,
            val_records=val2_records,
            n_train=len(train_records),
            selected_threshold=fixed_t,
            min_auto_accuracy_target=0.97,
        )
        v2_results[key] = s2.to_dict()

    payload: dict[str, Any] = {
        "evaluation_scope": "DAY4_DEVELOPMENT_BENCHMARK_AND_FILTERED_DISJOINT_V2_HOLDOUT (NOT_INDEPENDENT; NOT_TEST_LOCKED)",
        "seed": seed,
        "locked_test_status": {
            "ready": locked_status.passed,
            "locked_test_count": locked_status.split_counts.get("TEST_LOCKED", 0),
            "pending_reason": "Awaiting >= 300 genuinely hand-labelled non-AI evaluation verbatims.",
        },
        "dataset": {
            "n_train": len(train_records),
            "n_val_v1": len(val1_records),
            "n_val_v2": len(val2_records),
            "n_safety_slice": len(SAFETY_VALIDATION_CASES),
            "n_classes": len(set(y_train)),
            "v1_leakage": {
                "passed": rep1.passed,
                "val_vs_train": len(rep1.val_vs_train_leaks),
                "val_vs_dict": len(rep1.val_vs_dict_leaks),
            },
            "v2_leakage": {
                "passed": rep2.passed,
                "val_vs_train": len(rep2.val_vs_train_leaks),
                "val_vs_dict": len(rep2.val_vs_dict_leaks),
                "v1_vs_v2_overlaps": len(v1_v2_leaks),
            },
        },
        "champion_model": "candidate_e_two_stage_reranker",
        "champion_version": cand_e.model_version,
        "champion_selected_threshold_from_v1": champion_thresh,
        "reload_verified": reload_verified,
        "artifact_dir": str(hybrid_artifact_dir) if save_artifact else None,
        "artifact_files_bytes": artifact_files,
        "champion_metadata": cand_e.training_metadata,
        "v1_benchmark": v1_results,
        "v2_untouched_holdout": v2_results,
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
        "--mode",
        choices=("day3", "day4"),
        default="day4",
        help="Run Day 4 full candidate benchmark & hybrid freeze (default) or legacy Day 3 pipeline.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_HYBRID_ARTIFACT_DIR,
        help="Destination directory for safe JSON+NPZ model weights and manifest.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional output path to write detailed JSON validation report.",
    )
    args = parser.parse_args(argv)

    if args.mode == "day4":
        summary = run_day4_optimization_and_benchmark(
            seed=args.seed,
            hybrid_artifact_dir=args.artifact_dir,
            report_json_path=args.report_json,
        )
        print(
            json.dumps(
                {
                    "champion_model": summary["champion_model"],
                    "champion_version": summary["champion_version"],
                    "threshold": summary["champion_selected_threshold_from_v1"],
                    "reload_verified": summary["reload_verified"],
                    "dataset": summary["dataset"],
                    "v1_summary": {
                        k: {
                            "top1": v["top_1_accuracy"],
                            "top3": v["top_3_accuracy"],
                            "macro_f1": v["macro_f1"],
                            "thr": v["selected_threshold"],
                            "cov": v["auto_coding_coverage"],
                            "auto_acc": v["auto_coded_accuracy"],
                            "err": v["incorrect_auto_coded_count"],
                            "ece": v["top1_ece"],
                            "nll": v["multiclass_nll"],
                            "safe": f"{v['safety_pass_count']}/{v['safety_total_count']}",
                        }
                        for k, v in summary["v1_benchmark"].items()
                    },
                    "v2_summary": {
                        k: {
                            "top1": v["top_1_accuracy"],
                            "top3": v["top_3_accuracy"],
                            "macro_f1": v["macro_f1"],
                            "thr": v["selected_threshold"],
                            "cov": v["auto_coding_coverage"],
                            "auto_acc": v["auto_coded_accuracy"],
                            "err": v["incorrect_auto_coded_count"],
                            "ece": v["top1_ece"],
                            "nll": v["multiclass_nll"],
                            "safe": f"{v['safety_pass_count']}/{v['safety_total_count']}",
                        }
                        for k, v in summary["v2_untouched_holdout"].items()
                    },
                },
                indent=2,
            )
        )
        return 0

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
