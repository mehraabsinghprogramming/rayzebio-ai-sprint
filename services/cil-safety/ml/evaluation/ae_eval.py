"""
Model comparison, threshold selection, and error analysis utilities
for AE coding models evaluated strictly on development VALIDATION data.

Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import time
from typing import Any, Protocol, Sequence

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ml.ae_coding.gate import apply_confidence_gate
from ml.ae_coding.interface import AECodingResult, ReviewStatus

from .ae_dataset import AEExampleRecord, SAFETY_VALIDATION_CASES


class BatchAECoderProtocol(Protocol):
    model_version: str

    def code_batch(self, requests: Sequence[dict[str, Any]]) -> list[AECodingResult]: ...


@dataclass(frozen=True)
class ThresholdMetrics:
    """Validation metrics at a specific auto-coding confidence threshold."""

    threshold: float
    total_valid_items: int
    auto_coded_count: int
    human_review_count: int
    auto_coding_coverage: float
    human_review_rate: float
    auto_coded_accuracy: Optional[float]
    incorrect_auto_coded_count: int
    safety_false_auto_coded_count: int


@dataclass(frozen=True)
class ModelValidationSummary:
    """Complete validation benchmark summary for one AE coding candidate."""

    model_name: str
    model_version: str
    n_train: int
    n_val_in_domain: int
    n_val_safety_slice: int
    top_1_accuracy: float
    top_3_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    selected_threshold: float
    auto_coding_coverage: float
    human_review_rate: float
    auto_coded_accuracy: Optional[float]
    incorrect_auto_coded_count: int
    safety_pass_count: int
    safety_total_count: int
    safety_false_auto_coded_count: int
    batch_latency_ms_per_item: float
    single_latency_ms_per_item: float
    top1_brier_score: Optional[float]
    top1_ece: Optional[float]
    multiclass_nll: Optional[float]
    multiclass_brier: Optional[float]
    per_soc_summary: dict[str, dict[str, Any]]
    top_confusions: tuple[dict[str, Any], ...]
    representative_failures: tuple[dict[str, Any], ...]
    threshold_sweep: tuple[ThresholdMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["threshold_sweep"] = [asdict(t) for t in self.threshold_sweep]
        return payload


def _build_requests(verbatims: Sequence[str], prefix: str) -> list[dict[str, Any]]:
    return [
        {
            "verbatim": v,
            "ae_seq": f"{prefix}-{idx:04d}",
            "usubjid": "RZ-SIM-001-VAL-0001",
            "study_id": "RZ-SIM-001",
        }
        for idx, v in enumerate(verbatims, 1)
    ]


def evaluate_coder_on_validation(
    coder: BatchAECoderProtocol,
    *,
    model_name: str,
    val_records: Sequence[AEExampleRecord],
    n_train: int,
    thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
    selected_threshold: Optional[float] = None,
    min_auto_accuracy_target: float = 0.95,
    min_safe_threshold: float = 0.70,
) -> ModelValidationSummary:
    """
    Evaluate an AE coder strictly on held-out development VALIDATION data.

    Sweeps confidence thresholds cleanly using cached ranked predictions and
    computes Top-1, Top-3, Macro/Weighted P/R/F1, auto-coding safety, latency,
    SOC breakdown, confusion pairs, and failure samples.
    """
    val_reqs = _build_requests([r.verbatim for r in val_records], "VAL")
    safety_reqs = _build_requests([c[0] for c in SAFETY_VALIDATION_CASES], "SAFE")

    # Measure batch latency
    t0 = time.perf_counter()
    val_results = coder.code_batch(val_reqs)
    batch_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    batch_ms_per_item = round(batch_elapsed_ms / max(len(val_reqs), 1), 4)

    # Measure representative single-call latency across up to 30 items
    sample_single = val_reqs[:30]
    t1 = time.perf_counter()
    for s_req in sample_single:
        coder.code_batch([s_req])
    single_elapsed_ms = (time.perf_counter() - t1) * 1000.0
    single_ms_per_item = round(single_elapsed_ms / max(len(sample_single), 1), 4)

    safety_results = coder.code_batch(safety_reqs)

    # Unthresholded top-1 (rank 1 candidate regardless of review gate) and top-3 accuracy
    y_true = [r.term_id for r in val_records]
    y_pred_top1 = [
        res.top_candidates[0].term_id if res.top_candidates else "__NONE__"
        for res in val_results
    ]
    top1_hits = sum(int(t == p) for t, p in zip(y_true, y_pred_top1))
    top3_hits = sum(
        int(t in [c.term_id for c in res.top_candidates[:3]])
        for t, res in zip(y_true, val_results)
    )
    top_1_acc = top1_hits / max(len(y_true), 1)
    top_3_acc = top3_hits / max(len(y_true), 1)

    labels = sorted(set(y_true))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_top1, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_top1, labels=labels, average="weighted", zero_division=0
    )

    # Precompute ranker outputs once if coder exposes rank_candidates_batch or re-gate cleanly
    # Using top_candidates + ReviewStatus logic via apply_confidence_gate gives exact gate equivalence.
    from ml.preprocessing import preprocess_verbatim

    val_preps = [preprocess_verbatim(r.verbatim) for r in val_records]
    safety_preps = [preprocess_verbatim(c[0]) for c in SAFETY_VALIDATION_CASES]

    sweep_rows: list[ThresholdMetrics] = []
    conflict_margin = getattr(coder, "conflict_margin", 0.12)
    min_cand_floor = getattr(coder, "min_cosine_ood", getattr(coder, "min_candidate_score", 0.40))
    min_cand_conf = getattr(coder, "min_candidate_confidence", None)

    for thresh in thresholds:
        auto_ok = 0
        auto_err = 0
        review_cnt = 0
        for rec, prep, res in zip(val_records, val_preps, val_results):
            is_ood = len(res.top_candidates) == 0
            dec = apply_confidence_gate(
                preprocessed=prep,
                candidates=res.top_candidates,
                auto_code_threshold=float(thresh),
                conflict_margin=float(conflict_margin),
                min_candidate_score=float(min_cand_floor),
                min_candidate_confidence=min_cand_conf,
                is_ood_or_unknown=is_ood,
            )
            if dec.review_status == ReviewStatus.AUTO_CODED:
                if dec.top_1_term_id == rec.term_id:
                    auto_ok += 1
                else:
                    auto_err += 1
            else:
                review_cnt += 1

        safety_false_auto = 0
        for (verbatim, exp_status, _cat), prep, res in zip(
            SAFETY_VALIDATION_CASES, safety_preps, safety_results
        ):
            is_ood = len(res.top_candidates) == 0
            dec = apply_confidence_gate(
                preprocessed=prep,
                candidates=res.top_candidates,
                auto_code_threshold=float(thresh),
                conflict_margin=float(conflict_margin),
                min_candidate_score=float(min_cand_floor),
                min_candidate_confidence=min_cand_conf,
                is_ood_or_unknown=is_ood,
            )
            if dec.review_status == ReviewStatus.AUTO_CODED:
                safety_false_auto += 1

        auto_total = auto_ok + auto_err
        sweep_rows.append(
            ThresholdMetrics(
                threshold=round(float(thresh), 2),
                total_valid_items=len(val_records),
                auto_coded_count=auto_total,
                human_review_count=review_cnt,
                auto_coding_coverage=round(auto_total / max(len(val_records), 1), 4),
                human_review_rate=round(review_cnt / max(len(val_records), 1), 4),
                auto_coded_accuracy=(round(auto_ok / auto_total, 4) if auto_total > 0 else None),
                incorrect_auto_coded_count=auto_err,
                safety_false_auto_coded_count=safety_false_auto,
            )
        )

    # Select threshold on VALIDATION ONLY:
    # Maximise coverage among thresholds >= min_safe_threshold meeting accuracy >= min_auto_accuracy_target
    # (and 0 safety false auto-codes); if none meet target, choose highest safe threshold minimising errors.
    if selected_threshold is not None:
        chosen_row = min(sweep_rows, key=lambda r: abs(r.threshold - selected_threshold))
    else:
        eligible = [
            row
            for row in sweep_rows
            if row.threshold >= min_safe_threshold
            and row.safety_false_auto_coded_count == 0
            and row.auto_coded_accuracy is not None
            and row.auto_coded_accuracy >= min_auto_accuracy_target
        ]
        if eligible:
            # Prefer highest coverage; break ties toward tighter (higher) threshold for safety
            chosen_row = sorted(
                eligible,
                key=lambda r: (-r.auto_coding_coverage, -r.threshold),
            )[0]
        else:
            non_empty = [
                row
                for row in sweep_rows
                if row.threshold >= min_safe_threshold
                and row.safety_false_auto_coded_count == 0
                and row.auto_coded_count > 0
            ]
            if non_empty:
                chosen_row = sorted(
                    non_empty,
                    key=lambda r: (
                        r.incorrect_auto_coded_count,
                        -(r.auto_coded_accuracy or 0.0),
                        -r.auto_coding_coverage,
                    ),
                )[0]
            else:
                chosen_row = min(sweep_rows, key=lambda r: abs(r.threshold - 0.80))

    # Re-evaluate safety slice pass count at coder's configured threshold (or chosen threshold)
    active_thresh = chosen_row.threshold if selected_threshold is None else selected_threshold
    safety_pass = 0
    safety_false_auto = 0
    for (_verbatim, exp_status, _cat), prep, res in zip(
        SAFETY_VALIDATION_CASES, safety_preps, safety_results
    ):
        is_ood = len(res.top_candidates) == 0
        dec = apply_confidence_gate(
            preprocessed=prep,
            candidates=res.top_candidates,
            auto_code_threshold=float(active_thresh),
            conflict_margin=float(conflict_margin),
            min_candidate_score=float(min_cand_floor),
            min_candidate_confidence=min_cand_conf,
            is_ood_or_unknown=is_ood,
        )
        if dec.review_status == ReviewStatus.AUTO_CODED:
            safety_false_auto += 1
        if dec.review_status.value == exp_status:
            safety_pass += 1

    # Per-SOC breakdown, confusion pairs, and representative errors
    soc_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "top1_correct": 0, "top3_correct": 0})
    confusion_counter: Counter[tuple[str, str]] = Counter()
    failures: list[dict[str, Any]] = []

    for rec, res in zip(val_records, val_results):
        soc_stats[rec.soc]["total"] += 1
        top1_id = res.top_candidates[0].term_id if res.top_candidates else "__NONE__"
        top1_pt = res.top_candidates[0].preferred_term if res.top_candidates else "NONE"
        top3_ids = [c.term_id for c in res.top_candidates[:3]]
        is_top1 = top1_id == rec.term_id
        is_top3 = rec.term_id in top3_ids
        if is_top1:
            soc_stats[rec.soc]["top1_correct"] += 1
        else:
            confusion_counter[(rec.term_id, top1_id)] += 1
            failures.append(
                {
                    "example_id": rec.example_id,
                    "verbatim": rec.verbatim,
                    "gold_term_id": rec.term_id,
                    "gold_preferred_term": rec.preferred_term,
                    "pred_top1_term_id": top1_id,
                    "pred_top1_preferred_term": top1_pt,
                    "top1_confidence": res.top_candidates[0].confidence if res.top_candidates else 0.0,
                    "gold_in_top3": is_top3,
                    "review_status_default": res.review_status.value,
                }
            )
        if is_top3:
            soc_stats[rec.soc]["top3_correct"] += 1

    per_soc_formatted = {
        soc: {
            "total": st["total"],
            "top1_correct": st["top1_correct"],
            "top1_accuracy": round(st["top1_correct"] / max(st["total"], 1), 4),
            "top3_accuracy": round(st["top3_correct"] / max(st["total"], 1), 4),
        }
        for soc, st in sorted(soc_stats.items())
    }

    top_confusions = tuple(
        {"gold_term_id": g, "pred_term_id": p, "count": cnt}
        for (g, p), cnt in confusion_counter.most_common(12)
    )

    # Top-1 calibration metrics (Brier + 10-bin ECE) from ranked predictions
    conf_vals = np.array(
        [res.top_candidates[0].confidence if res.top_candidates else 0.0 for res in val_results],
        dtype=np.float64,
    )
    correct_vals = np.array([int(t == p) for t, p in zip(y_true, y_pred_top1)], dtype=np.float64)
    top1_brier = round(float(np.mean((conf_vals - correct_vals) ** 2)), 4) if len(y_true) > 0 else None
    ece_acc = 0.0
    if len(y_true) > 0:
        for b_idx in range(10):
            lo, hi = b_idx * 0.1, (b_idx + 1) * 0.1
            mask = (conf_vals >= lo) & (conf_vals <= hi if b_idx == 9 else conf_vals < hi)
            if np.any(mask):
                ece_acc += (np.sum(mask) / len(y_true)) * abs(
                    float(np.mean(conf_vals[mask])) - float(np.mean(correct_vals[mask]))
                )
    top1_ece = round(float(ece_acc), 4) if len(y_true) > 0 else None

    # Full multi-class probabilistic NLL & Brier when underlying engine exposes class probabilities
    multiclass_nll: Optional[float] = None
    multiclass_brier: Optional[float] = None
    engine = getattr(coder, "_engine", coder)
    if hasattr(engine, "predict_proba_verbatims") and hasattr(engine, "classes_"):
        probs_full = np.asarray(engine.predict_proba_verbatims([r.verbatim for r in val_records]), dtype=np.float64)
        cls_list = list(engine.classes_)
        cls_map = {str(c): i for i, c in enumerate(cls_list)}
        if all(t in cls_map for t in y_true) and probs_full.shape == (len(y_true), len(cls_list)):
            y_idx = np.array([cls_map[t] for t in y_true], dtype=int)
            p_gold = np.clip(probs_full[np.arange(len(y_true)), y_idx], 1e-12, 1.0)
            multiclass_nll = round(float(-np.mean(np.log(p_gold))), 4)
            y_onehot = np.zeros_like(probs_full)
            y_onehot[np.arange(len(y_true)), y_idx] = 1.0
            multiclass_brier = round(float(np.mean(np.sum((probs_full - y_onehot) ** 2, axis=1))), 4)

    return ModelValidationSummary(
        model_name=model_name,
        model_version=coder.model_version,
        n_train=n_train,
        n_val_in_domain=len(val_records),
        n_val_safety_slice=len(SAFETY_VALIDATION_CASES),
        top_1_accuracy=round(top_1_acc, 4),
        top_3_accuracy=round(top_3_acc, 4),
        macro_precision=round(float(macro_p), 4),
        macro_recall=round(float(macro_r), 4),
        macro_f1=round(float(macro_f1), 4),
        weighted_f1=round(float(weighted_f1), 4),
        selected_threshold=chosen_row.threshold,
        auto_coding_coverage=chosen_row.auto_coding_coverage,
        human_review_rate=chosen_row.human_review_rate,
        auto_coded_accuracy=chosen_row.auto_coded_accuracy,
        incorrect_auto_coded_count=chosen_row.incorrect_auto_coded_count,
        safety_pass_count=safety_pass,
        safety_total_count=len(SAFETY_VALIDATION_CASES),
        safety_false_auto_coded_count=safety_false_auto,
        batch_latency_ms_per_item=batch_ms_per_item,
        single_latency_ms_per_item=single_ms_per_item,
        top1_brier_score=top1_brier,
        top1_ece=top1_ece,
        multiclass_nll=multiclass_nll,
        multiclass_brier=multiclass_brier,
        per_soc_summary=per_soc_formatted,
        top_confusions=top_confusions,
        representative_failures=tuple(failures[:12]),
        threshold_sweep=tuple(sweep_rows),
    )


__all__ = [
    "BatchAECoderProtocol",
    "ModelValidationSummary",
    "ThresholdMetrics",
    "evaluate_coder_on_validation",
]
