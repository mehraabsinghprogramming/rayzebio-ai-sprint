"""
Focused unit tests for clinical AE verbatim preprocessing (`services/cil-safety/ml/preprocessing/`).
Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

import pytest

from ml.preprocessing import normalize_verbatim, preprocess_verbatim


def test_unicode_whitespace_punctuation_and_original_preservation() -> None:
    """Unicode compatibility glyphs, smart quotes, NBSP, and benign punctuation normalise cleanly."""
    raw = "  \u00a0Thrombocytopaenia,\u200b (Grade 2)  "
    prep = preprocess_verbatim(raw)

    assert prep.original_text == raw
    assert prep.normalized_text == "thrombocytopaenia, (grade 2)"
    assert prep.extracted_grade == 2
    assert prep.canonical_text == "thrombocytopenia grade 2"
    assert prep.matching_text == "thrombocytopenia"
    assert prep.has_negation is False
    assert prep.is_ambiguous is False


@pytest.mark.parametrize(
    ("raw", "expected_match"),
    [
        ("low plts", "low platelets"),
        ("thrombocytopaenia", "thrombocytopenia"),
        ("low hb", "low hemoglobin"),
        ("low neutrophils", "low neutrophils"),
        ("low neutros", "low neutrophils"),
        ("Grade 3 anemia", "anemia"),
        ("Diarrhoea", "diarrhea"),
        ("haematuria", "hematuria"),
        ("low K+", "low potassium"),
        ("high BP", "high blood pressure"),
    ],
)
def test_clinical_abbreviations_and_uk_us_spelling_normalization(raw: str, expected_match: str) -> None:
    """Common clinical abbreviations and UK/US medical spellings map deterministically."""
    prep = preprocess_verbatim(raw)
    assert prep.matching_text == expected_match
    assert prep.has_negation is False
    assert prep.has_uncertainty is False


def test_negation_and_qualifiers_never_silently_stripped() -> None:
    """Critical clinical words (no, not, denies, without, increased, decreased) stay intact."""
    for neg_phrase in (
        "No nausea",
        "Patient does not have vomiting",
        "Denies fever",
        "Without diarrhea",
        "Negative for rash",
        "Ruled out sepsis",
    ):
        prep = preprocess_verbatim(neg_phrase)
        assert prep.has_negation is True, neg_phrase
        assert len(prep.negation_cues) >= 1
        # Original negation tokens remain present in canonical_text
        for word in ("no", "not", "denies", "without", "negative", "ruled"):
            if word in neg_phrase.lower().split():
                assert word in prep.canonical_text

    # Qualifier direction preserved cleanly
    inc = preprocess_verbatim("increased creatinine")
    dec = preprocess_verbatim("decreased neutrophil count")
    assert "increased" in inc.matching_text
    assert "decreased" in dec.matching_text
    assert inc.has_negation is False
    assert dec.has_negation is False


def test_uncertainty_expressions_detected_and_preserved() -> None:
    """Possible, probable, suspected, query, and rule-out phrases trigger uncertainty review flags."""
    for phrase in (
        "Possible pneumonia",
        "Suspected acute kidney injury",
        "Query peripheral neuropathy",
        "Rule out pulmonary embolism",
        "Rash?",
    ):
        prep = preprocess_verbatim(phrase)
        assert prep.has_uncertainty is True, phrase
        assert len(prep.uncertainty_cues) >= 1


def test_ambiguous_and_multi_event_expressions_preserved_not_collapsed() -> None:
    """N/V, PE, DVT, fatigue/weakness, and compound phrases flag ambiguity safely."""
    nv = preprocess_verbatim("N/V")
    assert nv.normalized_text == "n/v"
    assert nv.is_ambiguous is True
    assert nv.is_multi_event is True
    assert nv.compound_segments == ("nausea", "vomiting")

    fw = preprocess_verbatim("fatigue/weakness")
    assert fw.is_ambiguous is True
    assert fw.is_multi_event is True
    assert fw.compound_segments == ("fatigue", "weakness")

    fc = preprocess_verbatim("fever and cough")
    assert fc.is_ambiguous is True
    assert fc.is_multi_event is True

    pe = preprocess_verbatim("PE")
    assert pe.is_ambiguous is True

    # Unambiguous single syndromic phrasing with 'and'/'with' must NOT false-trigger multi-event
    fn = preprocess_verbatim("fever and neutropenia")
    assert fn.is_multi_event is False
    assert fn.is_ambiguous is False

    # Full unambiguous PT 'Pulmonary Embolism' must not be falsely blocked like bare 'PE'
    full_pe = preprocess_verbatim("Pulmonary Embolism")
    assert full_pe.is_ambiguous is False


def test_empty_and_invalid_inputs() -> None:
    """Empty/whitespace strings return is_empty=True cleanly; non-strings raise TypeError."""
    for empty in ("", "   ", "\u00a0\t\n"):
        prep = preprocess_verbatim(empty)
        assert prep.is_empty is True
        assert prep.normalized_text == ""
        assert prep.canonical_text == ""
        assert prep.tokens == ()

    for bad in (None, 123, ["nausea"]):
        with pytest.raises(TypeError):
            preprocess_verbatim(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            normalize_verbatim(bad)  # type: ignore[arg-type]
