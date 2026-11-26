"""
RapidFuzz string-similarity baseline AE coding model.
Author: Mehraab Singh (ML Owner)

Matches investigator-written verbatims against preferred terms, synonyms,
abbreviations, and spelling variants from the demonstration dictionary
(`TERM_DICTIONARY`), returning up to 3 distinct ranked preferred-term candidates.

IMPORTANT: RapidFuzz similarity scores in ``[0.0, 1.0]`` are lexical string
similarity ratios, NOT calibrated statistical probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Union

from rapidfuzz import fuzz

from ml.config import AUTO_CODE_THRESHOLD
from ml.preprocessing import PreprocessedVerbatim, preprocess_verbatim
from ml.terminology import TERM_DICTIONARY, ClinicalTerm, TermDictionary

from .gate import apply_confidence_gate
from .interface import (
    AECodingRequest,
    AECodingResult,
    TermCandidate,
    validate_request,
)

BASELINE_MODEL_VERSION = "CIL-AE-RAPIDFUZZ-v0.3-DEMO"
ScorerName = Literal["ratio", "token_sort_ratio", "token_set_ratio", "wratio", "hybrid"]


@dataclass(frozen=True)
class _LookupEntry:
    term: ClinicalTerm
    canonical_form: str
    raw_normalized_form: str
    is_short_abbrev: bool
    is_preferred_term: bool


def _token_similarity(a: str, b: str, scorer: ScorerName) -> float:
    """Compute a deterministic RapidFuzz similarity in [0.0, 1.0]."""
    if scorer == "ratio":
        return fuzz.ratio(a, b) / 100.0
    if scorer == "token_sort_ratio":
        return fuzz.token_sort_ratio(a, b) / 100.0
    if scorer == "token_set_ratio":
        base = fuzz.token_set_ratio(a, b) / 100.0
        len_ratio = min(len(a), len(b)) / max(len(a), len(b)) if max(len(a), len(b)) else 0.0
        return base * (0.75 + 0.25 * len_ratio)
    if scorer == "wratio":
        return fuzz.WRatio(a, b) / 100.0
    if scorer == "hybrid":
        r = fuzz.ratio(a, b) / 100.0
        tsort = fuzz.token_sort_ratio(a, b) / 100.0
        tset = fuzz.token_set_ratio(a, b) / 100.0
        len_ratio = min(len(a), len(b)) / max(len(a), len(b)) if max(len(a), len(b)) else 0.0
        return 0.45 * r + 0.35 * tsort + 0.20 * (tset * (0.65 + 0.35 * len_ratio))
    raise ValueError(f"Unsupported RapidFuzz scorer: {scorer!r}")


class RapidFuzzAECoder:
    """
    Deterministic RapidFuzz lexical baseline for adverse-event verbatim coding.

    Deduplicates across all lookup forms per ``term_id`` so multiple synonyms of the
    same clinical concept never occupy multiple slots in the top-3 candidates.
    """

    def __init__(
        self,
        *,
        dictionary: Optional[TermDictionary] = None,
        scorer: ScorerName = "hybrid",
        auto_code_threshold: float = AUTO_CODE_THRESHOLD,
        min_candidate_score: float = 0.48,
        conflict_margin: float = 0.08,
        model_version: str = BASELINE_MODEL_VERSION,
    ) -> None:
        self.dictionary = dictionary or TERM_DICTIONARY
        self.scorer = scorer
        self.auto_code_threshold = auto_code_threshold
        self.min_candidate_score = min_candidate_score
        self.conflict_margin = conflict_margin
        self.model_version = model_version
        self._entries: list[_LookupEntry] = self._build_index(self.dictionary)

    @staticmethod
    def _build_index(dictionary: TermDictionary) -> list[_LookupEntry]:
        entries: list[_LookupEntry] = []
        for term in dictionary.terms:
            seen_pairs: set[tuple[str, str]] = set()
            pt_canon = preprocess_verbatim(term.preferred_term, dictionary=dictionary).matching_text
            for raw_s in term.all_lookup_strings():
                prep = preprocess_verbatim(raw_s, dictionary=dictionary)
                canon = prep.matching_text
                raw_norm = prep.normalized_text
                if not canon or (canon, raw_norm) in seen_pairs:
                    continue
                seen_pairs.add((canon, raw_norm))
                is_short = len(raw_norm) <= 4 and " " not in raw_norm
                entries.append(
                    _LookupEntry(
                        term=term,
                        canonical_form=canon,
                        raw_normalized_form=raw_norm,
                        is_short_abbrev=is_short,
                        is_preferred_term=(canon == pt_canon),
                    )
                )
        return entries

    def _score_query(
        self,
        canon_query: str,
        raw_norm_query: str,
    ) -> dict[str, tuple[ClinicalTerm, float, str, bool]]:
        """Return best ``(term, score, match_method, is_preferred)`` per distinct ``term_id``."""
        best_by_id: dict[str, tuple[ClinicalTerm, float, str, bool]] = {}
        query_is_short = (len(raw_norm_query) <= 4 and " " not in raw_norm_query) or (
            len(canon_query) <= 4 and " " not in canon_query
        )

        for entry in self._entries:
            if raw_norm_query == entry.raw_normalized_form or canon_query == entry.canonical_form:
                score = 1.0
                method = "exact"
            elif entry.is_short_abbrev or query_is_short:
                # Guard short abbreviations against accidental partial/cross-abbreviation hits
                # while still scoring expanded canonical text when both forms expanded meaningfully.
                if (
                    len(canon_query) > 4
                    and len(entry.canonical_form) > 4
                    and " " in canon_query
                    and " " in entry.canonical_form
                ):
                    score = min(0.99, _token_similarity(canon_query, entry.canonical_form, self.scorer))
                else:
                    raw_ratio = fuzz.ratio(raw_norm_query, entry.raw_normalized_form) / 100.0
                    score = (
                        raw_ratio
                        if (len(raw_norm_query) <= 4 and len(entry.raw_normalized_form) <= 4 and raw_ratio >= 0.90)
                        else 0.0
                    )
                method = "rapidfuzz"
            else:
                # Score exclusively on preprocessed canonical forms so UK/US spelling and expanded
                # clinical abbreviations compare on the same semantic footing (never raw 'hb' vs 'bp').
                score = min(0.99, _token_similarity(canon_query, entry.canonical_form, self.scorer))
                method = "rapidfuzz"

            if score <= 0.0:
                continue

            tid = entry.term.term_id
            prev = best_by_id.get(tid)
            if prev is None or (score > prev[1]) or (
                score == prev[1] and entry.is_preferred_term and not prev[3]
            ):
                best_by_id[tid] = (entry.term, float(round(score, 6)), method, entry.is_preferred_term)

        return best_by_id

    def rank_candidates(
        self,
        verbatim: str,
        *,
        top_k: int = 3,
    ) -> tuple[PreprocessedVerbatim, list[TermCandidate], bool]:
        """Rank up to *top_k* distinct clinical term candidates for *verbatim*."""
        preprocessed = preprocess_verbatim(verbatim, dictionary=self.dictionary)
        if preprocessed.is_empty:
            return preprocessed, [], True

        merged: dict[str, tuple[ClinicalTerm, float, str, bool]] = self._score_query(
            preprocessed.matching_text, preprocessed.normalized_text
        )

        # Include segment queries as candidate-discovery hints ONLY for ambiguous/compound inputs
        if preprocessed.is_ambiguous and preprocessed.compound_segments:
            for seg in preprocessed.compound_segments:
                seg_prep = preprocess_verbatim(seg, dictionary=self.dictionary)
                if not seg_prep.matching_text:
                    continue
                scored_seg = self._score_query(seg_prep.matching_text, seg_prep.normalized_text)
                for tid, (term, score, method, is_pt) in scored_seg.items():
                    weighted = round(score * 0.85, 6)
                    prev = merged.get(tid)
                    if prev is None or weighted > prev[1]:
                        merged[tid] = (term, weighted, method, is_pt)

        if not merged:
            return preprocessed, [], True

        ranked = sorted(
            merged.values(),
            key=lambda item: (-item[1], not item[3], item[0].ambiguous, item[0].term_id),
        )

        visible = [item for item in ranked if item[1] >= 0.25][:top_k]
        candidates = [
            TermCandidate(
                term_id=term.term_id,
                preferred_term=term.preferred_term,
                soc=term.soc,
                score=round(min(1.0, max(0.0, score)), 4),
                # Heuristic lexical similarity proxy (explicitly NOT a calibrated probability)
                confidence=round(min(1.0, max(0.0, score)), 4),
                match_method=method,
            )
            for term, score, method, _ in visible
        ]
        is_unknown = len(candidates) == 0 or candidates[0].score < self.min_candidate_score
        return preprocessed, candidates, is_unknown

    def code(self, request: Union[AECodingRequest, dict]) -> AECodingResult:
        """Code one adverse event request using the RapidFuzz lexical baseline."""
        if isinstance(request, dict):
            errors = validate_request(request)
            if errors:
                raise ValueError("; ".join(f"{e.field}: {e.message}" for e in errors))
            req = AECodingRequest.model_validate(request)
        elif isinstance(request, AECodingRequest):
            errors = validate_request(request)
            if errors:
                raise ValueError("; ".join(f"{e.field}: {e.message}" for e in errors))
            req = request
        else:
            raise TypeError(
                f"RapidFuzzAECoder.code expects AECodingRequest or dict, got {type(request).__name__!r}"
            )

        preprocessed, candidates, is_unknown = self.rank_candidates(req.verbatim, top_k=3)
        decision = apply_confidence_gate(
            preprocessed=preprocessed,
            candidates=candidates,
            auto_code_threshold=self.auto_code_threshold,
            conflict_margin=self.conflict_margin,
            min_candidate_score=self.min_candidate_score,
            is_ood_or_unknown=is_unknown,
        )

        reason = decision.review_reason
        if decision.review_status.value == "AUTO_CODED":
            heuristic_note = (
                "[HEURISTIC_RAPIDFUZZ_SCORE] Coded using RapidFuzz lexical similarity "
                "(similarity score is not a calibrated statistical probability)."
            )
            reason = f"{heuristic_note}; {reason}" if reason else heuristic_note

        return AECodingResult(
            ae_seq=req.ae_seq,
            usubjid=req.usubjid,
            verbatim=req.verbatim,
            verbatim_normalized=preprocessed.normalized_text,
            top_candidates=decision.top_candidates,
            top_1_term_id=decision.top_1_term_id,
            top_1_confidence=decision.top_1_confidence,
            review_status=decision.review_status,
            review_reason=reason,
            is_ambiguous=decision.is_ambiguous,
            model_version=self.model_version,
            disclaimer=(
                "RAPIDFUZZ LEXICAL BASELINE — Similarity scores are uncalibrated lexical "
                "ratios on the non-official CIL demonstration dictionary."
            ),
        )

    def code_batch(
        self, requests: Sequence[Union[AECodingRequest, dict]]
    ) -> list[AECodingResult]:
        """Deterministically code a batch of AE coding requests."""
        return [self.code(req) for req in requests]


__all__ = ["BASELINE_MODEL_VERSION", "RapidFuzzAECoder", "ScorerName"]
