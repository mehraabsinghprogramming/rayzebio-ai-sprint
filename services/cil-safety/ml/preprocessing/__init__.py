"""
Clinical AE verbatim preprocessing package.
Author: Mehraab Singh (ML Owner)

Exposes both lightweight backward-compatible normalisation
(:func:`normalize_verbatim`) and full clinical preprocessing with
abbreviation expansion, UK/US spelling unification, grade separation,
negation/uncertainty preservation, and multi-event ambiguity detection
(:func:`preprocess_verbatim`, :class:`PreprocessedVerbatim`).
"""

from .normalizer import (
    CLINICAL_ABBREVIATIONS,
    PreprocessedVerbatim,
    normalize_verbatim,
    preprocess_verbatim,
)

__all__ = [
    "CLINICAL_ABBREVIATIONS",
    "PreprocessedVerbatim",
    "normalize_verbatim",
    "preprocess_verbatim",
]
