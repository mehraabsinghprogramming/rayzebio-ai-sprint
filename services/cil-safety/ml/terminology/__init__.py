"""
CIL Safety ML – Terminology sub-package.

DISCLAIMER: All terminology in this package is a DEMONSTRATION DICTIONARY ONLY.
It is NOT MedDRA-validated and NOT for clinical or regulatory use.
"""

from .dictionary import (
    ALLOWED_SOCS,
    ClinicalTerm,
    DISCLAIMER_TEXT,
    TERM_DICTIONARY,
    TermDictionary,
    validate_dictionary,
)

__all__ = [
    "ClinicalTerm",
    "TermDictionary",
    "TERM_DICTIONARY",
    "validate_dictionary",
    "DISCLAIMER_TEXT",
    "ALLOWED_SOCS",
]
