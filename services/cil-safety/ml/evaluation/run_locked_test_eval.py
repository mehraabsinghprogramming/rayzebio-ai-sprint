"""
Independent Human Annotation Preparation & Locked-Test (``TEST_LOCKED``) Evaluation CLI.

Author: Mehraab Singh (ML Owner)

Strict Integrity Rules:
1. NEVER fabricates human labels or automatically sets ``is_human_verified=True``.
2. Enforces ``TEST_LOCKED >= 300`` genuinely human-labelled (``is_ai_generated=False``,
   ``is_human_verified=True``) examples with zero exact or RapidFuzz (>= 0.90) leakage
   against ``TERM_DICTIONARY``, ``TRAIN``, ``DEV_BENCHMARK_V1``, and ``DEV_HOLDOUT_V2``.
3. Exits cleanly with status code ``2`` and explicit ``PENDING_HUMAN_ANNOTATIONS`` diagnostics
   whenever readiness checks fail — never silently bypassing locked-test guards.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Optional, Sequence, Union

# Ensure services/cil-safety is importable when run as standalone CLI
_ML_PKG_PARENT = str(Path(__file__).resolve().parents[2])
if _ML_PKG_PARENT not in sys.path:
    sys.path.insert(0, _ML_PKG_PARENT)

from ml.ae_coding import AECoder
from ml.evaluation.ae_dataset import (
    AEExampleRecord,
    build_ae_development_dataset,
    build_ae_holdout_v2_dataset,
)
from ml.evaluation.ae_eval import evaluate_coder_on_validation
from ml.evaluation.plan import (
    AnnotationRecord,
    SplitType,
    check_locked_test_readiness,
    detect_near_duplicates,
)
from ml.preprocessing import normalize_verbatim
from ml.terminology import TERM_DICTIONARY


def compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> Optional[float]:
    """Compute exact inter-annotator Cohen's kappa over dual-coded annotation pairs."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        return None
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(int(a == b) for a, b in zip(labels_a, labels_b)) / n
    p_e = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )
    if p_e >= 1.0 - 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def prepare_blinded_annotation_workbook(
    raw_verbatims: Sequence[str],
    output_csv: Union[str, Path],
    *,
    source_label: str = "external_blinded_pool",
    near_dup_threshold: float = 0.90,
) -> dict[str, Any]:
    """
    Prepare a scrubbed, model-blinded CSV workbook for independent human clinical coders.

    Removes any predicted labels/confidences and filters out any verbatim colliding
    (>= ``near_dup_threshold``) with ``TERM_DICTIONARY``, ``TRAIN``, ``DEV_BENCHMARK_V1``,
    or ``DEV_HOLDOUT_V2`` so curated ``TEST_LOCKED`` items remain genuinely unseen.
    """
    train_recs, val1_recs, _ = build_ae_development_dataset(seed=42)
    val2_recs = build_ae_holdout_v2_dataset()

    ref_strings = (
        [s for t in TERM_DICTIONARY.terms for s in t.all_lookup_strings()]
        + [r.verbatim for r in train_recs]
        + [r.verbatim for r in val1_recs]
        + [r.verbatim for r in val2_recs]
    )
    ref_norms = [normalize_verbatim(s) for s in ref_strings]

    from rapidfuzz import fuzz

    cutoff = near_dup_threshold * 100.0
    accepted: list[str] = []
    seen_batch: list[str] = []
    rejected_count = 0

    for raw in raw_verbatims:
        norm = normalize_verbatim(raw)
        if not norm:
            rejected_count += 1
            continue
        is_dup = any(fuzz.ratio(norm, r) >= cutoff for r in ref_norms) or any(
            fuzz.ratio(norm, prev) >= cutoff for prev in seen_batch
        )
        if is_dup:
            rejected_count += 1
            continue
        seen_batch.append(norm)
        accepted.append(raw.strip())

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "item_id",
        "source_pool",
        "verbatim",
        "annotator_id",
        "gold_term_id",
        "gold_preferred_term",
        "split",
        "is_ai_generated",
        "is_human_verified",
        "annotation_date",
        "ambiguous",
        "ambiguity_note",
        "secondary_annotator_id",
        "secondary_gold_term_id",
        "notes",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, text in enumerate(accepted, 1):
            writer.writerow(
                {
                    "item_id": f"BLIND-{idx:04d}",
                    "source_pool": source_label,
                    "verbatim": text,
                    "annotator_id": "AWAITING",
                    "gold_term_id": "",
                    "gold_preferred_term": "",
                    "split": SplitType.TEST_LOCKED.value,
                    "is_ai_generated": "False",
                    "is_human_verified": "False",
                    "annotation_date": "",
                    "ambiguous": "False",
                    "ambiguity_note": "",
                    "secondary_annotator_id": "",
                    "secondary_gold_term_id": "",
                    "notes": "Blinded — do not inspect model outputs prior to coding.",
                }
            )

    return {
        "output_csv": str(out_path),
        "input_count": len(raw_verbatims),
        "accepted_blinded_count": len(accepted),
        "rejected_near_duplicate_or_empty": rejected_count,
    }


def load_human_annotations_csv(csv_path: Union[str, Path]) -> tuple[list[AnnotationRecord], Optional[float]]:
    """Parse human-completed annotation CSV and compute Cohen's kappa when dual-coded."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {path}")

    def _as_bool(raw: Any) -> bool:
        return str(raw).strip().lower() in ("true", "1", "yes")

    records: list[AnnotationRecord] = []
    dual_a: list[str] = []
    dual_b: list[str] = []

    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_split = str(row.get("split", "")).strip() or SplitType.TEST_LOCKED.value
            if raw_split not in {s.value for s in SplitType}:
                # AWAITING_ANNOTATION or draft rows stay outside TEST_LOCKED readiness
                split_enum = SplitType.VALIDATION
            else:
                split_enum = SplitType(raw_split)

            gold_tid = str(row.get("gold_term_id", "")).strip() or None
            gold_pt = str(row.get("gold_preferred_term", "")).strip() or None
            ann_date = str(row.get("annotation_date", "")).strip() or None
            ambig = _as_bool(row.get("ambiguous", False))
            rec = AnnotationRecord(
                verbatim=str(row["verbatim"]),
                annotator_id=str(row.get("annotator_id", "")).strip() or "UNKNOWN",
                gold_term_id=gold_tid,
                gold_preferred_term=gold_pt,
                split=split_enum,
                is_ai_generated=_as_bool(row.get("is_ai_generated", True)),
                is_human_verified=_as_bool(row.get("is_human_verified", False)),
                annotation_date=ann_date,
                ambiguous=ambig,
            )
            records.append(rec)

            sec_tid = str(row.get("secondary_gold_term_id", "")).strip()
            if gold_tid and sec_tid and rec.is_human_verified and not rec.is_ai_generated:
                dual_a.append(gold_tid)
                dual_b.append(sec_tid)

    kappa = compute_cohens_kappa(dual_a, dual_b)
    return records, kappa


def run_locked_test_evaluation(
    *,
    annotations_csv: Optional[Union[str, Path]] = None,
    output_report_json: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """
    Verify strict ``TEST_LOCKED`` readiness and, only if genuinely ready, evaluate
    the frozen production ``AECoder()`` cleanly on unbiased human annotations.
    """
    train_recs, val1_recs, _ = build_ae_development_dataset(seed=42)
    val2_recs = build_ae_holdout_v2_dataset()
    dev_records = [r.to_annotation_record() for r in (train_recs + val1_recs + val2_recs)]
    dict_strings = [s for t in TERM_DICTIONARY.terms for s in t.all_lookup_strings()]

    human_records: list[AnnotationRecord] = []
    cohens_kappa: Optional[float] = None
    if annotations_csv is not None and Path(annotations_csv).is_file():
        human_records, cohens_kappa = load_human_annotations_csv(annotations_csv)

    combined_records = dev_records + human_records
    readiness = check_locked_test_readiness(
        combined_records,
        dictionary_strings=dict_strings,
    )

    if not readiness.passed:
        payload: dict[str, Any] = {
            "status": "PENDING_HUMAN_ANNOTATIONS",
            "ready": False,
            "locked_test_count": readiness.split_counts.get(SplitType.TEST_LOCKED.value, 0),
            "required_minimum": 300,
            "inter_annotator_cohens_kappa": cohens_kappa,
            "errors": readiness.errors,
            "warnings": readiness.warnings,
            "note": (
                "Independent locked test evaluation NOT run because >= 300 genuinely "
                "hand-labelled non-AI non-leaking TEST_LOCKED annotations are not yet present."
            ),
        }
        if output_report_json is not None:
            Path(output_report_json).parent.mkdir(parents=True, exist_ok=True)
            Path(output_report_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    # Genuinely ready -> run frozen production AECoder ONCE without modification
    locked_recs = [
        r
        for r in human_records
        if r.split == SplitType.TEST_LOCKED and r.gold_term_id is not None and not r.ambiguous
    ]
    eval_examples = [
        AEExampleRecord(
            example_id=f"LOCKED-{i:04d}",
            term_id=r.gold_term_id or "",
            preferred_term=r.gold_preferred_term or "",
            soc=(TERM_DICTIONARY.get_by_id(r.gold_term_id or "") or TERM_DICTIONARY.terms[0]).soc,
            verbatim=r.verbatim,
            verbatim_normalized=normalize_verbatim(r.verbatim),
            verbatim_canonical=normalize_verbatim(r.verbatim),
            split=SplitType.TEST_LOCKED,
            source="human_clinical_annotation",
            augmentation_type="locked_human_test",
            group_id=f"LOCKED::{i}",
            is_ai_generated=False,
            is_human_verified=True,
        )
        for i, r in enumerate(locked_recs, 1)
    ]

    coder = AECoder()
    eval_summary = evaluate_coder_on_validation(
        coder,
        model_name="Frozen Production HybridRerankerAECoder (TEST_LOCKED)",
        val_records=eval_examples,
        n_train=len(train_recs),
        selected_threshold=coder.auto_code_threshold,
    )
    csv_sha = hashlib.sha256(Path(annotations_csv).read_bytes()).hexdigest() if annotations_csv else ""
    payload = {
        "status": "COMPLETED_LOCKED_TEST_EVALUATION",
        "ready": True,
        "locked_test_count": readiness.split_counts.get(SplitType.TEST_LOCKED.value, 0),
        "non_ambiguous_scored_count": len(eval_examples),
        "annotations_sha256": csv_sha,
        "inter_annotator_cohens_kappa": cohens_kappa,
        "frozen_model_version": coder.model_version,
        "frozen_threshold": coder.auto_code_threshold,
        "results": eval_summary.to_dict(),
    }
    if output_report_json is not None:
        Path(output_report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_report_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify TEST_LOCKED human annotation readiness and execute frozen evaluation."
    )
    parser.add_argument(
        "--annotations-csv",
        type=Path,
        default=None,
        help="Path to human-verified annotation CSV.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional output path to save readiness/evaluation JSON.",
    )
    args = parser.parse_args(argv)
    result = run_locked_test_evaluation(
        annotations_csv=args.annotations_csv,
        output_report_json=args.report_json,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
