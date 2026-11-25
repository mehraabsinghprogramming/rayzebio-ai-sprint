"""Unit tests for the original non-MedDRA CIL demonstration terminology dictionary."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pandas as pd

from ml.terminology import (
    ALLOWED_SOCS,
    DISCLAIMER_TEXT,
    TERM_DICTIONARY,
    ClinicalTerm,
    TermDictionary,
    validate_dictionary,
)


def _clone_terms() -> list[ClinicalTerm]:
    """Return a deep-enough copy of TERM_DICTIONARY terms for negative validation tests."""
    return [
        dataclasses.replace(
            t,
            synonyms=list(t.synonyms),
            abbreviations=list(t.abbreviations),
            spelling_variants=list(t.spelling_variants),
        )
        for t in TERM_DICTIONARY.terms
    ]


def test_dictionary_size_and_soc_coverage() -> None:
    """Dictionary meets minimum >=60 size (100 terms) across all 13 allowed SOCs with CIL-* IDs."""
    assert len(TERM_DICTIONARY) >= 60
    assert len(TERM_DICTIONARY) == 100

    socs = {t.soc for t in TERM_DICTIONARY.terms}
    assert len(socs) == 13
    assert socs == ALLOWED_SOCS

    meddra_code_re = re.compile(r"^\d{8}$")
    for term in TERM_DICTIONARY.terms:
        assert term.term_id.startswith("CIL-")
        assert not meddra_code_re.match(term.term_id)


def test_validate_dictionary_passes_cleanly() -> None:
    """validate_dictionary(TERM_DICTIONARY) passes with zero errors and complete stats."""
    report = validate_dictionary(TERM_DICTIONARY)
    assert TERM_DICTIONARY.validate() == report
    assert report["valid"] is True
    assert report["errors"] == []

    stats = report["stats"]
    assert stats["total_terms"] == 100
    assert stats["soc_categories_covered"] == 13
    assert stats["synonym_count"] > 0
    assert stats["total_lookup_strings"] > 100


def test_identifier_and_case_insensitive_preferred_term_uniqueness() -> None:
    """Every term_id and lowercased preferred_term is unique and non-empty."""
    ids = [t.term_id.strip() for t in TERM_DICTIONARY.terms]
    pts = [t.preferred_term.lower().strip() for t in TERM_DICTIONARY.terms]

    assert all(ids)
    assert all(pts)
    assert len(ids) == len(set(ids))
    assert len(pts) == len(set(pts))


def test_non_meddra_enforcement_on_every_term_and_negative_checks() -> None:
    """Every term strictly sets is_official_meddra=False and carries a non-empty disclaimer."""
    for term in TERM_DICTIONARY.terms:
        assert term.is_official_meddra is False
        assert isinstance(term.disclaimer, str) and term.disclaimer.strip()
        assert "Not MedDRA-validated" in term.disclaimer

    # Inject is_official_meddra=True -> must fail validation
    bad_meddra = _clone_terms()
    bad_meddra[0] = dataclasses.replace(bad_meddra[0], is_official_meddra=True)
    res_meddra = validate_dictionary(TermDictionary(bad_meddra))
    assert res_meddra["valid"] is False
    assert any("is_official_meddra" in err for err in res_meddra["errors"])

    # Inject empty disclaimer -> must fail validation
    bad_disclaimer = _clone_terms()
    bad_disclaimer[0] = dataclasses.replace(bad_disclaimer[0], disclaimer="   ")
    res_disc = validate_dictionary(TermDictionary(bad_disclaimer))
    assert res_disc["valid"] is False
    assert any("disclaimer" in err for err in res_disc["errors"])


def test_zero_self_duplicates_and_synonym_conflict_validation() -> None:
    """No term contains self-duplicates; injected conflicts, duplicates, or <60 terms fail validation."""
    for term in TERM_DICTIONARY.terms:
        all_strs = (
            [term.preferred_term]
            + term.synonyms
            + term.abbreviations
            + term.spelling_variants
        )
        normed = [s.lower().strip() for s in all_strs]
        assert len(normed) == len(set(normed)), f"Self-duplicate on {term.term_id}: {all_strs}"

    # 1. Non-ambiguous cross-term synonym collision -> valid=False
    colliding = _clone_terms()
    colliding[0].synonyms.append("shared test collision")
    colliding[1].synonyms.append("Shared Test Collision")
    res_collision = validate_dictionary(TermDictionary(colliding))
    assert res_collision["valid"] is False
    assert any("non-ambiguous" in err for err in res_collision["errors"])

    # 2. Self-duplicate within a single term -> valid=False
    self_dup = _clone_terms()
    self_dup[0].abbreviations.append(self_dup[0].synonyms[0])
    res_self_dup = validate_dictionary(TermDictionary(self_dup))
    assert res_self_dup["valid"] is False
    assert any("self-duplicate" in err for err in res_self_dup["errors"])

    # 3. Duplicate term_id -> valid=False
    dup_id = _clone_terms()
    dup_id[1] = dataclasses.replace(dup_id[1], term_id=dup_id[0].term_id)
    res_dup_id = validate_dictionary(TermDictionary(dup_id))
    assert res_dup_id["valid"] is False
    assert any("Duplicate term_id" in err for err in res_dup_id["errors"])

    # 4. Case-insensitive duplicate preferred_term -> valid=False
    dup_pt = _clone_terms()
    dup_pt[1] = dataclasses.replace(dup_pt[1], preferred_term=dup_pt[0].preferred_term.upper())
    res_dup_pt = validate_dictionary(TermDictionary(dup_pt))
    assert res_dup_pt["valid"] is False
    assert any("Duplicate preferred_term" in err for err in res_dup_pt["errors"])

    # 5. Fewer than 60 terms -> valid=False
    too_small = TermDictionary(_clone_terms()[:59])
    res_small = validate_dictionary(too_small)
    assert res_small["valid"] is False
    assert any("60" in err for err in res_small["errors"])

    # 6. Ambiguous term missing ambiguity_note -> valid=False
    missing_note = _clone_terms()
    missing_note[0] = dataclasses.replace(missing_note[0], ambiguous=True, ambiguity_note="")
    res_note = validate_dictionary(TermDictionary(missing_note))
    assert res_note["valid"] is False
    assert any("ambiguity_note" in err for err in res_note["errors"])

    # 7. Disallowed SOC -> valid=False
    bad_soc = _clone_terms()
    bad_soc[0] = dataclasses.replace(bad_soc[0], soc="Invented Unknown SOC")
    res_soc = validate_dictionary(TermDictionary(bad_soc))
    assert res_soc["valid"] is False
    assert any("allowed SOC set" in err for err in res_soc["errors"])


def test_ambiguous_terms_nv_pe_dvt_and_soc_placements() -> None:
    """Ambiguous abbreviations N/V, PE, DVT are properly flagged with explanatory ambiguity_note."""
    ambiguous_terms = TERM_DICTIONARY.get_ambiguous_terms()
    assert len(ambiguous_terms) >= 5
    for term in ambiguous_terms:
        assert term.ambiguous is True
        assert term.ambiguity_note.strip() != ""

    # N/V -> CIL-GI-003 (Nausea and Vomiting)
    nv_matches = TERM_DICTIONARY.search_synonyms("N/V")
    assert len(nv_matches) == 1
    assert nv_matches[0].term_id == "CIL-GI-003"
    assert nv_matches[0].ambiguous is True
    assert "CIL-GI-001" in nv_matches[0].ambiguity_note

    # PE -> CIL-AE-008, CIL-RS-004, CIL-RS-005 (all ambiguous=True with notes)
    pe_matches = TERM_DICTIONARY.search_synonyms("PE")
    assert {t.term_id for t in pe_matches} == {"CIL-AE-008", "CIL-RS-004", "CIL-RS-005"}
    assert all(t.ambiguous and t.ambiguity_note.strip() for t in pe_matches)

    # DVT -> CIL-AE-008 (ambiguous=True) and CIL-VA-003 (specific Deep Vein Thrombosis)
    dvt_matches = TERM_DICTIONARY.search_synonyms("DVT")
    dvt_by_id = {t.term_id: t for t in dvt_matches}
    assert "CIL-AE-008" in dvt_by_id
    assert dvt_by_id["CIL-AE-008"].ambiguous is True
    assert "DVT" in dvt_by_id["CIL-AE-008"].ambiguity_note
    assert "CIL-VA-003" in dvt_by_id

    # Verify SOC placements fixed in Phase 2
    assert TERM_DICTIONARY.get_by_id("CIL-SK-006").soc == "Gastrointestinal Disorders"
    assert TERM_DICTIONARY.get_by_id("CIL-SK-007").soc == "Respiratory, Thoracic and Mediastinal Disorders"


def test_json_serialization_round_trip(tmp_path: Path, cil_safety_dir: Path) -> None:
    """dictionary_data.json loads cleanly via TermDictionary.from_json and round-trips identically."""
    data_json_path = cil_safety_dir / "ml" / "terminology" / "dictionary_data.json"
    assert data_json_path.is_file()

    with open(data_json_path, "r", encoding="utf-8") as fh:
        raw_payload = json.load(fh)
    assert raw_payload["disclaimer"] == DISCLAIMER_TEXT
    assert len(raw_payload["terms"]) == 100

    loaded_from_repo = TermDictionary.from_json(str(data_json_path))
    assert len(loaded_from_repo) == len(TERM_DICTIONARY)
    assert loaded_from_repo.terms == TERM_DICTIONARY.terms
    assert validate_dictionary(loaded_from_repo)["valid"] is True

    round_trip_path = tmp_path / "nested" / "dictionary_roundtrip.json"
    TERM_DICTIONARY.save_json(str(round_trip_path))
    reloaded = TermDictionary.from_json(str(round_trip_path))
    assert reloaded.terms == TERM_DICTIONARY.terms


def test_lookup_helpers_and_to_dataframe() -> None:
    """get_by_id, get_by_preferred_term, search_synonyms, get_ambiguous_terms, and to_dataframe work cleanly."""
    plt_term = TERM_DICTIONARY.get_by_id("CIL-AE-001")
    assert plt_term is not None
    assert plt_term.preferred_term == "Thrombocytopenia"
    assert TERM_DICTIONARY.get_by_id("  CIL-AE-001  ") == plt_term
    assert TERM_DICTIONARY.get_by_id("") is None
    assert TERM_DICTIONARY.get_by_id("CIL-DOES-NOT-EXIST") is None

    anaemia = TERM_DICTIONARY.get_by_preferred_term("  anaemia  ")
    assert anaemia is not None
    assert anaemia.term_id == "CIL-AE-004"
    assert TERM_DICTIONARY.get_by_preferred_term("") is None
    assert TERM_DICTIONARY.get_by_preferred_term("Nonexistent Event") is None

    assert [t.term_id for t in TERM_DICTIONARY.search_synonyms("low plts")] == ["CIL-AE-001"]
    assert [t.term_id for t in TERM_DICTIONARY.search_synonyms("LOW ANC")] == ["CIL-AE-002"]
    assert [t.term_id for t in TERM_DICTIONARY.search_synonyms("thrombocytopaenia")] == ["CIL-AE-001"]
    assert TERM_DICTIONARY.search_synonyms("   ") == []
    assert TERM_DICTIONARY.search_synonyms("completely unknown string xyz") == []

    df = TERM_DICTIONARY.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    assert list(df.columns) == [
        "term_id",
        "preferred_term",
        "soc",
        "synonyms",
        "abbreviations",
        "spelling_variants",
        "ambiguous",
        "ambiguity_note",
        "is_official_meddra",
        "disclaimer",
    ]
    assert (df["is_official_meddra"] == False).all()  # noqa: E712
