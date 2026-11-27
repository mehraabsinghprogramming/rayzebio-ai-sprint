"""
Shared safety and confidence review gate for AE coding engines.
Author: Mehraab Singh (ML Owner)

Ensures consistent, policy-preserving human-review routing across both the
RapidFuzz baseline and trained scikit-learn TF-IDF + Logistic Regression models:
- Empty / invalid inputs -> REVIEW_REQUIRED
- Negated expressions ("no nausea", "denies vomiting") -> REVIEW_REQUIRED
- Uncertain / rule-out expressions ("possible pneumonia") -> REVIEW_REQUIRED
- Compound / polysemous verbatims ("N/V", "PE", "DVT") -> AMBIGUOUS
- Unknown / out-of-distribution inputs -> REVIEW_REQUIRED (top_candidates empty)
- Close runner-up candidates below margin -> CONFLICT or REVIEW_REQUIRED
- Below confidence threshold -> REVIEW_REQUIRED (never AUTO_CODED)
- >= threshold & clean safety checks -> AUTO_CODED
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ml.config import AUTO_CODE_THRESHOLD
from ml.preprocessing import PreprocessedVerbatim

from .interface import ReviewStatus, TermCandidate


@dataclass(frozen=True)
class GateDecision:
    """Deterministic safety-gate decision for one AE coding request."""

    top_candidates: list[TermCandidate]
    top_1_term_id: Optional[str]
    top_1_confidence: float
    review_status: ReviewStatus
    review_reason: Optional[str]
    is_ambiguous: bool


def apply_confidence_gate(
    *,
    preprocessed: PreprocessedVerbatim,
    candidates: list[TermCandidate],
    auto_code_threshold: float = AUTO_CODE_THRESHOLD,
    conflict_margin: float = 0.12,
    min_candidate_score: float = 0.40,
    min_candidate_confidence: Optional[float] = None,
    is_ood_or_unknown: bool = False,
) -> GateDecision:
    """
    Enforce clinical safety checks and confidence thresholding on ranked candidates.

    No prediction below *auto_code_threshold*, negated, uncertain, ambiguous,
    conflicting, or out-of-distribution may ever receive ``ReviewStatus.AUTO_CODED``.
    """
    if not (0.0 <= auto_code_threshold <= 1.0):
        raise ValueError(f"auto_code_threshold must be in [0.0, 1.0], got {auto_code_threshold!r}")

    # Guarantee distinct term_ids, at most 3 candidates
    seen_ids: set[str] = set()
    unique_candidates: list[TermCandidate] = []
    for cand in candidates:
        if cand.term_id not in seen_ids:
            seen_ids.add(cand.term_id)
            unique_candidates.append(cand)
        if len(unique_candidates) == 3:
            break

    # 1. Empty / blank input
    if preprocessed.is_empty:
        return GateDecision(
            top_candidates=[],
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason="[EMPTY_INPUT] Verbatim is blank after normalisation; manual review required.",
            is_ambiguous=False,
        )

    # 1b. Prompt injection / punctuation-only / non-clinical noise
    if preprocessed.is_unsafe_or_injected:
        return GateDecision(
            top_candidates=[],
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason=(
                "[UNSAFE_OR_NONCLINICAL_INPUT] Detected non-clinical markup, injection pattern, or non-alphabetic input; "
                "manual review required."
            ),
            is_ambiguous=False,
        )

    # 2. Negated expression ("no nausea", "denies chest pain", "without fever")
    if preprocessed.has_negation:
        cues = ", ".join(preprocessed.negation_cues)
        return GateDecision(
            top_candidates=unique_candidates if not is_ood_or_unknown else [],
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason=(
                f"[NEGATED_EXPRESSION] Detected negation cue(s) ({cues}); "
                "must not auto-code negated findings as active adverse events."
            ),
            is_ambiguous=False,
        )

    # 3. Uncertain / rule-out expression ("possible pneumonia", "suspected sepsis")
    if preprocessed.has_uncertainty:
        cues = ", ".join(preprocessed.uncertainty_cues)
        return GateDecision(
            top_candidates=unique_candidates if not is_ood_or_unknown else [],
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason=(
                f"[UNCERTAIN_EXPRESSION] Detected uncertainty cue(s) ({cues}); "
                "manual clinical confirmation required."
            ),
            is_ambiguous=False,
        )

    # 4. Ambiguous / multi-event expression ("N/V", "PE", "DVT", "fatigue/weakness")
    if preprocessed.is_ambiguous or preprocessed.is_multi_event:
        triggers = "; ".join(preprocessed.ambiguous_triggers) or "compound or polysemous verbatim"
        return GateDecision(
            top_candidates=unique_candidates,
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.AMBIGUOUS,
            review_reason=(
                f"[AMBIGUOUS_EXPRESSION] Verbatim {preprocessed.original_text!r} triggered ambiguity review "
                f"({triggers}). Clinical coder confirmation required (clarifications.md Q4)."
            ),
            is_ambiguous=True,
        )

    # 5. Unknown / unsupported / out-of-distribution input
    below_score_floor = bool(
        unique_candidates
        and unique_candidates[0].score < min_candidate_score
        and unique_candidates[0].confidence < min_candidate_score
    )
    below_conf_floor = bool(
        unique_candidates
        and min_candidate_confidence is not None
        and unique_candidates[0].confidence < min_candidate_confidence
    )
    if is_ood_or_unknown or not unique_candidates or below_score_floor or below_conf_floor:
        return GateDecision(
            top_candidates=[],
            top_1_term_id=None,
            top_1_confidence=0.0,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason=(
                f"[UNKNOWN_OR_UNSUPPORTED_TERM] No supported dictionary candidate exceeded "
                f"minimum relevance floor (score>={min_candidate_score:.2f}"
                + (
                    f", confidence>={min_candidate_confidence:.2f}"
                    if min_candidate_confidence is not None
                    else ""
                )
                + ")."
            ),
            is_ambiguous=False,
        )

    top1 = unique_candidates[0]
    margin = (
        top1.confidence - unique_candidates[1].confidence
        if len(unique_candidates) >= 2
        else 1.0
    )

    # 6. Competing close candidates check (only conflict if runner-up is also non-trivial)
    if (
        len(unique_candidates) >= 2
        and unique_candidates[1].confidence >= 0.25
        and margin < conflict_margin
    ):
        return GateDecision(
            top_candidates=unique_candidates,
            top_1_term_id=top1.term_id,
            top_1_confidence=top1.confidence,
            review_status=ReviewStatus.CONFLICT,
            review_reason=(
                f"[COMPETING_CANDIDATES_LOW_MARGIN] Top-1 ({top1.term_id}={top1.confidence:.3f}) and "
                f"Top-2 ({unique_candidates[1].term_id}={unique_candidates[1].confidence:.3f}) differ by "
                f"{margin:.3f} < {conflict_margin:.2f}; human adjudication required."
            ),
            is_ambiguous=False,
        )

    # 7. Below configured auto-coding confidence threshold
    if top1.confidence < auto_code_threshold:
        return GateDecision(
            top_candidates=unique_candidates,
            top_1_term_id=top1.term_id,
            top_1_confidence=top1.confidence,
            review_status=ReviewStatus.REVIEW_REQUIRED,
            review_reason=(
                f"[BELOW_CONFIDENCE_THRESHOLD] Top-1 confidence ({top1.confidence:.3f}) is below "
                f"threshold ({auto_code_threshold:.2f}); manual coder confirmation required."
            ),
            is_ambiguous=False,
        )

    # 8. Safe AUTO_CODED decision (>= threshold, unambiguous, non-negated, clean margin)
    note_parts: list[str] = []
    if preprocessed.extracted_grade is not None:
        note_parts.append(
            f"[INFO_GRADE_TAG_EXTRACTED] Detected grade {preprocessed.extracted_grade} in verbatim; coded clinical concept."
        )
    if preprocessed.applied_expansions:
        note_parts.append(
            f"[INFO_ABBREV_EXPANDED] {', '.join(preprocessed.applied_expansions)}"
        )

    return GateDecision(
        top_candidates=unique_candidates,
        top_1_term_id=top1.term_id,
        top_1_confidence=top1.confidence,
        review_status=ReviewStatus.AUTO_CODED,
        review_reason="; ".join(note_parts) if note_parts else None,
        is_ambiguous=False,
    )


__all__ = ["GateDecision", "apply_confidence_gate"]
