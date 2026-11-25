"""
Preprocessing utilities for AE verbatim text.
Author: Mehraab Singh (ML Owner)

Day 2 implementation: basic normalisation only.
Day 3 will add:
  - Medical abbreviation expansion (e.g. "N/V" -> "nausea/vomiting")
  - Spelling correction via edit-distance dictionary
  - Original demonstration terminology synonym lookup
  - Tokenisation for TF-IDF and semantic embedding pipelines
"""

from __future__ import annotations

import re


def normalize_verbatim(text: str) -> str:
    """
    Apply basic normalisation to an AE verbatim string.

    Steps
    -----
    1. Strip leading/trailing whitespace.
    2. Lowercase the entire string.
    3. Collapse runs of multiple spaces into a single space.

    Parameters
    ----------
    text:
        Raw verbatim string as recorded in the clinical database.

    Returns
    -------
    str
        Cleaned, lowercase verbatim ready for downstream term-matching.

    Notes
    -----
    More sophisticated preprocessing (abbreviation expansion, spell-correction,
    original demonstration terminology synonym lookup) will be added in the Day 3 sprint.
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize_verbatim expects str, got {type(text).__name__!r}")

    # 1. Strip
    text = text.strip()

    # 2. Lowercase
    text = text.lower()

    # 3. Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)

    return text


__all__ = ["normalize_verbatim"]
