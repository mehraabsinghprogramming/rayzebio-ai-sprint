"""
CIL Safety ML – Clinical Terminology Dictionary
================================================

DISCLAIMER
----------
This module provides a DEMONSTRATION dictionary for internal ML development
and testing only. It is NOT a MedDRA-validated terminology, NOT suitable for
regulatory submissions, and NOT for clinical use. All entries are manually
curated for the RayzeBio CIL sprint and must be superseded by an official
controlled vocabulary before any production deployment.

Author: RayzeBio ML Team (Mehraab Singh)
Version: CIL-ML-v0.1-DEMO
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PANDAS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DISCLAIMER_TEXT = (
    "NON-OFFICIAL: This is a demonstration dictionary only. Not MedDRA-validated."
)

ALLOWED_SOCS = {
    "Blood and Lymphatic System Disorders",
    "Gastrointestinal Disorders",
    "General Disorders and Administration Site Conditions",
    "Metabolism and Nutrition Disorders",
    "Musculoskeletal and Connective Tissue Disorders",
    "Nervous System Disorders",
    "Renal and Urinary Disorders",
    "Skin and Subcutaneous Tissue Disorders",
    "Vascular Disorders",
    "Respiratory, Thoracic and Mediastinal Disorders",
    "Investigations",
    "Cardiac Disorders",
    "Infections and Infestations",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ClinicalTerm:
    """A single clinical adverse-event term in the demonstration dictionary."""

    term_id: str
    preferred_term: str
    soc: str
    synonyms: List[str]
    abbreviations: List[str]
    spelling_variants: List[str]
    ambiguous: bool
    ambiguity_note: str
    is_official_meddra: bool = False   # ALWAYS False – this is NOT MedDRA
    disclaimer: str = DISCLAIMER_TEXT

    def all_lookup_strings(self) -> List[str]:
        """Return every string that could identify this term (lowercase)."""
        candidates = (
            [self.preferred_term]
            + self.synonyms
            + self.abbreviations
            + self.spelling_variants
        )
        return [s.lower().strip() for s in candidates if s and s.strip()]


# ---------------------------------------------------------------------------
# TermDictionary
# ---------------------------------------------------------------------------

class TermDictionary:
    """In-memory lookup table for :class:`ClinicalTerm` objects."""

    def __init__(self, terms: List[ClinicalTerm]) -> None:
        self.terms = terms
        self._by_id: Dict[str, ClinicalTerm] = {t.term_id: t for t in terms}
        self._by_preferred: Dict[str, ClinicalTerm] = {
            t.preferred_term.lower().strip(): t for t in terms
        }

    # --- basic lookups ---

    def get_by_id(self, term_id: str) -> Optional[ClinicalTerm]:
        """Return the term with the given *term_id*, or ``None``."""
        if not term_id:
            return None
        return self._by_id.get(term_id.strip())

    def get_by_preferred_term(self, term: str) -> Optional[ClinicalTerm]:
        """Case-insensitive lookup by preferred term name."""
        if not term:
            return None
        return self._by_preferred.get(term.lower().strip())

    def search_synonyms(self, query: str) -> List[ClinicalTerm]:
        """Return all terms whose synonym/abbreviation/variant set contains *query*."""
        if not query or not query.strip():
            return []
        q = query.lower().strip()
        results = []
        for term in self.terms:
            if q in term.all_lookup_strings():
                results.append(term)
        return results

    def get_ambiguous_terms(self) -> List[ClinicalTerm]:
        """Return every term flagged as ambiguous."""
        return [t for t in self.terms if t.ambiguous]

    # --- validation ---

    def validate(self) -> dict:
        """Run integrity checks and return a validation report."""
        return validate_dictionary(self)

    # --- pandas ---

    def to_dataframe(self):  # -> pd.DataFrame
        """Convert dictionary to a :class:`pandas.DataFrame`."""
        if not _PANDAS_AVAILABLE:  # pragma: no cover
            raise ImportError("pandas is required for to_dataframe()")
        rows = []
        for t in self.terms:
            rows.append({
                "term_id": t.term_id,
                "preferred_term": t.preferred_term,
                "soc": t.soc,
                "synonyms": "|".join(t.synonyms),
                "abbreviations": "|".join(t.abbreviations),
                "spelling_variants": "|".join(t.spelling_variants),
                "ambiguous": t.ambiguous,
                "ambiguity_note": t.ambiguity_note,
                "is_official_meddra": t.is_official_meddra,
                "disclaimer": t.disclaimer,
            })
        return pd.DataFrame(rows)

    # --- serialisation ---

    def save_json(self, path: str) -> None:
        """Serialise dictionary to JSON at *path*."""
        payload = {
            "disclaimer": DISCLAIMER_TEXT,
            "version": "CIL-ML-v0.1-DEMO",
            "terms": [asdict(t) for t in self.terms],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "TermDictionary":
        """Load a dictionary previously saved with :meth:`save_json`."""
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        terms = []
        for d in payload["terms"]:
            terms.append(ClinicalTerm(**d))
        return cls(terms)

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return f"<TermDictionary terms={len(self.terms)}>"


# ---------------------------------------------------------------------------
# validate_dictionary()
# ---------------------------------------------------------------------------

def validate_dictionary(dictionary: TermDictionary) -> dict:
    """
    Run integrity checks on *dictionary*.

    Checks
    ------
    - Minimum 60 terms
    - Unique non-empty ``term_id`` and ``preferred_term`` (case-insensitive)
    - Required fields non-empty (including ``disclaimer`` and ``ambiguity_note`` when ambiguous)
    - Allowed SOC values only
    - ``is_official_meddra`` strictly ``False``
    - No self-duplicate strings within a single term across
      ``preferred_term + synonyms + abbreviations + spelling_variants`` (error)
    - Cross-term string collisions across ``preferred_term + synonyms + abbreviations +
      spelling_variants``: expected ambiguity warning if colliding with an ``ambiguous=True``
      term (and at most one ``ambiguous=False`` term), error if two or more ``ambiguous=False``
      terms collide.

    Returns
    -------
    dict with keys:
        valid   : bool
        errors  : list[str]
        warnings: list[str]
        stats   : dict
    """
    errors: List[str] = []
    warnings: List[str] = []
    terms = dictionary.terms

    # 1. Minimum size
    if len(terms) < 60:
        errors.append(f"Dictionary has only {len(terms)} terms; minimum required is 60.")

    # 2. Unique term_ids
    seen_ids: Dict[str, int] = {}
    for t in terms:
        tid = t.term_id.strip() if t.term_id else ""
        if tid in seen_ids and tid:
            errors.append(f"Duplicate term_id: {t.term_id}")
        if tid:
            seen_ids[tid] = seen_ids.get(tid, 0) + 1

    # 3. Unique preferred_terms (case-insensitive)
    seen_preferred: Dict[str, str] = {}
    for t in terms:
        key = t.preferred_term.lower().strip() if t.preferred_term else ""
        if key and key in seen_preferred:
            errors.append(
                f"Duplicate preferred_term (case-insensitive): "
                f"'{t.preferred_term}' (also seen as '{seen_preferred[key]}')"
            )
        if key:
            seen_preferred[key] = t.preferred_term

    # 4. Required fields non-empty
    for t in terms:
        if not t.term_id or not t.term_id.strip():
            errors.append("Empty term_id on a record.")
        if not t.preferred_term or not t.preferred_term.strip():
            errors.append(f"Empty preferred_term on {t.term_id}.")
        if not t.soc or not t.soc.strip():
            errors.append(f"Empty soc on {t.term_id}.")
        if not t.disclaimer or not t.disclaimer.strip():
            errors.append(f"{t.term_id}: disclaimer must be non-empty.")
        if t.ambiguous and (not t.ambiguity_note or not t.ambiguity_note.strip()):
            errors.append(
                f"{t.term_id} ({t.preferred_term}): ambiguous=True but ambiguity_note is empty."
            )

    # 5. SOC values in allowed set
    for t in terms:
        if t.soc not in ALLOWED_SOCS:
            errors.append(
                f"{t.term_id}: SOC '{t.soc}' is not in the allowed SOC set."
            )

    # 6. is_official_meddra always False
    for t in terms:
        if t.is_official_meddra is not False:
            errors.append(
                f"{t.term_id}: is_official_meddra must always be False in this demo dictionary."
            )

    # 7. Self-duplicates within a single term + cross-term collision check
    #    Check across preferred_term + synonyms + abbreviations + spelling_variants
    cross_term_map: Dict[str, List[ClinicalTerm]] = {}
    for t in terms:
        field_entries = (
            [("preferred_term", t.preferred_term)]
            + [("synonyms", s) for s in t.synonyms]
            + [("abbreviations", a) for a in t.abbreviations]
            + [("spelling_variants", v) for v in t.spelling_variants]
        )
        seen_on_term: Dict[str, str] = {}
        unique_keys_for_term: List[str] = []
        for field_name, raw_val in field_entries:
            norm = raw_val.lower().strip() if raw_val else ""
            if not norm:
                if field_name != "preferred_term":
                    errors.append(
                        f"{t.term_id} ({t.preferred_term}): empty string in {field_name}."
                    )
                continue
            if norm in seen_on_term:
                errors.append(
                    f"{t.term_id} ({t.preferred_term}): self-duplicate string '{raw_val}' "
                    f"in {field_name} (already present in {seen_on_term[norm]})."
                )
            else:
                seen_on_term[norm] = field_name
                unique_keys_for_term.append(norm)

        for norm in unique_keys_for_term:
            cross_term_map.setdefault(norm, []).append(t)

    # Evaluate cross-term collisions across distinct terms
    collision_count = 0
    for lookup_str, owners in cross_term_map.items():
        if len(owners) <= 1:
            continue
        collision_count += 1
        non_ambig_owners = [o for o in owners if not o.ambiguous]
        ambig_owners = [o for o in owners if o.ambiguous]
        owner_ids = [o.term_id for o in owners]
        if len(non_ambig_owners) >= 2:
            errors.append(
                f"Lookup string '{lookup_str}' collides across multiple non-ambiguous terms: "
                f"{[o.term_id for o in non_ambig_owners]} (all terms: {owner_ids})"
            )
        elif ambig_owners:
            warnings.append(
                f"Expected ambiguity collision for '{lookup_str}' across terms {owner_ids} "
                f"(flagged ambiguous on {[o.term_id for o in ambig_owners]})"
            )

    # --- stats ---
    ambiguous_terms = [t for t in terms if t.ambiguous]
    socs_covered = {t.soc for t in terms}
    synonym_count = sum(len(t.synonyms) for t in terms)
    abbreviation_count = sum(len(t.abbreviations) for t in terms)
    spelling_variant_count = sum(len(t.spelling_variants) for t in terms)
    total_lookup_strings = sum(len(t.all_lookup_strings()) for t in terms)

    stats = {
        "total_terms": len(terms),
        "soc_categories_covered": len(socs_covered),
        "soc_categories": sorted(socs_covered),
        "ambiguous_terms": len(ambiguous_terms),
        "ambiguous_term_ids": [t.term_id for t in ambiguous_terms],
        "synonym_count": synonym_count,
        "abbreviation_count": abbreviation_count,
        "spelling_variant_count": spelling_variant_count,
        "total_lookup_strings": total_lookup_strings,
        "synonym_conflict_count": collision_count,
    }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Term data – 100 entries
# ---------------------------------------------------------------------------

_TERMS_RAW: List[ClinicalTerm] = [

    # ===================================================================
    # Blood and Lymphatic System Disorders  (CIL-AE-*)   13 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-AE-001",
        preferred_term="Thrombocytopenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low platelets", "reduced platelets", "plt decrease", "decreased platelet count"],
        abbreviations=["low plts"],
        spelling_variants=["thrombocytopaenia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-002",
        preferred_term="Neutropenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low neutrophils", "reduced neutrophils", "decreased neutrophil count"],
        abbreviations=["low ANC", "low neutros"],
        spelling_variants=["neutropaenia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-003",
        preferred_term="Lymphopenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low lymphocytes", "reduced lymphocytes", "decreased lymphocyte count"],
        abbreviations=["low lymphs"],
        spelling_variants=["lymphopaenia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-004",
        preferred_term="Anaemia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low haemoglobin", "low hemoglobin", "reduced red cells", "decreased haemoglobin"],
        abbreviations=["low hb", "low Hgb"],
        spelling_variants=["anemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-005",
        preferred_term="Febrile Neutropenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["fever with low neutrophils", "neutropenic fever", "fever and neutropenia"],
        abbreviations=["FN"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-006",
        preferred_term="Leukopenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low white blood cells", "decreased white cell count"],
        abbreviations=["low WBC", "low leucocytes"],
        spelling_variants=["leucopenia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-007",
        preferred_term="Pancytopenia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["low blood counts", "low all blood cells", "global cytopenias"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-008",
        preferred_term="Thromboembolism",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["blood clot", "thromboembolic event", "venous thromboembolism"],
        abbreviations=["DVT", "PE", "VTE"],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "Abbreviation 'DVT' refers specifically to Deep Vein Thrombosis and 'PE' to "
            "Pulmonary Embolism — these are distinct events that may be coded separately. "
            "Use preferred term or consult CRF to disambiguate."
        ),
    ),
    ClinicalTerm(
        term_id="CIL-AE-009",
        preferred_term="Polycythaemia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["elevated red cell mass", "increased red blood cells", "erythrocytosis"],
        abbreviations=["PV"],
        spelling_variants=["polycythemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-010",
        preferred_term="Coagulopathy",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["clotting abnormality", "bleeding tendency", "coagulation disorder"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-011",
        preferred_term="Bone Marrow Suppression",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["myelosuppression", "bone marrow toxicity", "marrow suppression"],
        abbreviations=["BMS"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-AE-012",
        preferred_term="Aplastic Anaemia",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["bone marrow failure", "marrow aplasia"],
        abbreviations=["AA"],
        spelling_variants=["aplastic anemia"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Gastrointestinal Disorders  (CIL-GI-*)   15 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-GI-001",
        preferred_term="Nausea",
        soc="Gastrointestinal Disorders",
        synonyms=["feeling sick", "queasy", "nauseous feeling", "sick feeling"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-002",
        preferred_term="Vomiting",
        soc="Gastrointestinal Disorders",
        synonyms=["emesis", "retching", "being sick", "throwing up"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-003",
        preferred_term="Nausea and Vomiting",
        soc="Gastrointestinal Disorders",
        synonyms=["nausea/vomiting", "N and V", "nausea with vomiting"],
        abbreviations=["N/V", "N&V"],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "Abbreviation 'N/V' and the combined term may map to either a single combined "
            "event (Nausea and Vomiting, CIL-GI-003) or to separate events (CIL-GI-001 and "
            "CIL-GI-002). Requires coding review to determine whether one or two AE records "
            "should be created."
        ),
    ),
    ClinicalTerm(
        term_id="CIL-GI-004",
        preferred_term="Diarrhoea",
        soc="Gastrointestinal Disorders",
        synonyms=["loose stools", "loose bowels", "frequent loose stools", "liquid stools"],
        abbreviations=["loose BMs"],
        spelling_variants=["diarrhea"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-005",
        preferred_term="Constipation",
        soc="Gastrointestinal Disorders",
        synonyms=["difficulty passing stools", "hard stools", "infrequent bowel movements"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-006",
        preferred_term="Mucositis",
        soc="Gastrointestinal Disorders",
        synonyms=["mouth sores", "oral ulcers", "oral inflammation", "oral mucosa inflammation", "oral mucositis", "mucosal inflammation"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-007",
        preferred_term="Dysphagia",
        soc="Gastrointestinal Disorders",
        synonyms=["difficulty swallowing", "swallowing difficulty", "trouble swallowing"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-008",
        preferred_term="Abdominal Pain",
        soc="Gastrointestinal Disorders",
        synonyms=["stomach pain", "belly pain", "abdominal discomfort", "abdominal cramps"],
        abbreviations=["abd pain"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-009",
        preferred_term="Dyspepsia",
        soc="Gastrointestinal Disorders",
        synonyms=["indigestion", "upset stomach", "epigastric discomfort"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-010",
        preferred_term="Gastroesophageal Reflux",
        soc="Gastrointestinal Disorders",
        synonyms=["heartburn", "acid reflux", "acid indigestion", "gastric reflux"],
        abbreviations=["GERD", "GORD"],
        spelling_variants=["gastro-oesophageal reflux"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-011",
        preferred_term="Rectal Bleeding",
        soc="Gastrointestinal Disorders",
        synonyms=["blood in stool", "bloody stools", "per rectal bleeding", "haematochezia"],
        abbreviations=["PR bleed"],
        spelling_variants=["hematochezia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-012",
        preferred_term="Ileus",
        soc="Gastrointestinal Disorders",
        synonyms=["paralytic ileus", "bowel standstill", "intestinal stasis", "bowel obstruction"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "'Bowel obstruction' is used as a synonym colloquially but is a distinct entity "
            "(mechanical vs. functional obstruction). Verbatims containing 'bowel obstruction' "
            "should be reviewed before coding to Ileus."
        ),
    ),
    ClinicalTerm(
        term_id="CIL-GI-013",
        preferred_term="Pancreatitis",
        soc="Gastrointestinal Disorders",
        synonyms=["pancreatic inflammation", "inflamed pancreas", "acute pancreatitis"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-014",
        preferred_term="Hepatotoxicity",
        soc="Gastrointestinal Disorders",
        synonyms=["liver toxicity", "elevated LFTs", "hepatic injury", "liver damage"],
        abbreviations=["hepatotox"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GI-015",
        preferred_term="Colitis",
        soc="Gastrointestinal Disorders",
        synonyms=["bowel inflammation", "intestinal inflammation", "colon inflammation"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # General Disorders and Administration Site Conditions  (CIL-GE-*)   10 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-GE-001",
        preferred_term="Fatigue",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["tiredness", "exhaustion", "lethargy", "malaise", "lack of energy"],
        abbreviations=["fatigue/weakness"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-002",
        preferred_term="Pain",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["pain NOS", "unspecified pain", "generalised pain"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-003",
        preferred_term="Oedema",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["swelling", "fluid retention", "pitting oedema", "peripheral swelling"],
        abbreviations=[],
        spelling_variants=["edema"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-004",
        preferred_term="Fever",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["pyrexia", "high temperature", "elevated body temperature", "febrile"],
        abbreviations=["temp spike", "febrile episode"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-005",
        preferred_term="Chills",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["rigors", "shivering", "rigours", "cold chills"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-006",
        preferred_term="Asthenia",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["weakness", "generalised weakness", "physical weakness", "bodily weakness"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-007",
        preferred_term="Infusion-Related Reaction",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["infusion reaction", "hypersensitivity reaction to infusion", "infusion hypersensitivity"],
        abbreviations=["IRR"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-008",
        preferred_term="Weight Loss",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["weight decrease", "cachexia", "unintentional weight loss", "decreased body weight"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-009",
        preferred_term="Anorexia",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["decreased appetite", "loss of appetite", "reduced appetite", "poor appetite"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-010",
        preferred_term="Night Sweats",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["nocturnal sweating", "excessive sweating at night", "hyperhidrosis nocturnal"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Musculoskeletal and Connective Tissue Disorders  (CIL-MS-*)   5 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-MS-001",
        preferred_term="Bone Pain",
        soc="Musculoskeletal and Connective Tissue Disorders",
        synonyms=["osseous pain", "bony pain", "bone ache", "skeletal pain"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MS-002",
        preferred_term="Myalgia",
        soc="Musculoskeletal and Connective Tissue Disorders",
        synonyms=["muscle pain", "muscle aches", "muscle soreness", "musculoskeletal pain"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MS-003",
        preferred_term="Arthralgia",
        soc="Musculoskeletal and Connective Tissue Disorders",
        synonyms=["joint pain", "joint ache", "articular pain"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MS-004",
        preferred_term="Back Pain",
        soc="Musculoskeletal and Connective Tissue Disorders",
        synonyms=["lumbar pain", "lower back pain", "lumbago", "spinal pain"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MS-005",
        preferred_term="Fracture",
        soc="Musculoskeletal and Connective Tissue Disorders",
        synonyms=["broken bone", "pathological fracture", "stress fracture", "bone fracture"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Nervous System Disorders  (CIL-NS-*)   7 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-NS-001",
        preferred_term="Peripheral Neuropathy",
        soc="Nervous System Disorders",
        synonyms=["tingling in hands", "numbness in feet", "peripheral tingling", "nerve damage"],
        abbreviations=["PN", "periph neuropathy"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-002",
        preferred_term="Headache",
        soc="Nervous System Disorders",
        synonyms=["cephalalgia", "head pain", "cephalgia", "cranial pain"],
        abbreviations=["HA"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-003",
        preferred_term="Dizziness",
        soc="Nervous System Disorders",
        synonyms=["vertigo", "lightheadedness", "light-headedness", "unsteadiness", "giddiness"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-004",
        preferred_term="Cognitive Impairment",
        soc="Nervous System Disorders",
        synonyms=["brain fog", "chemo brain", "cognitive dysfunction", "memory problems", "concentration difficulties"],
        abbreviations=["chemo fog"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-005",
        preferred_term="Dysgeusia",
        soc="Nervous System Disorders",
        synonyms=["taste changes", "metallic taste", "altered taste", "taste disturbance", "abnormal taste"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-006",
        preferred_term="Peripheral Sensory Neuropathy",
        soc="Nervous System Disorders",
        synonyms=["sensory neuropathy", "numbness", "tingling", "sensory loss in extremities"],
        abbreviations=["PSN"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-007",
        preferred_term="Insomnia",
        soc="Nervous System Disorders",
        synonyms=["sleep disturbance", "difficulty sleeping", "poor sleep", "sleeplessness"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Renal and Urinary Disorders  (CIL-RE-*)   5 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-RE-001",
        preferred_term="Elevated Creatinine",
        soc="Renal and Urinary Disorders",
        synonyms=["creatinine rise", "increased creatinine", "renal impairment", "raised creatinine"],
        abbreviations=["creat elevation"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RE-002",
        preferred_term="Acute Kidney Injury",
        soc="Renal and Urinary Disorders",
        synonyms=["acute renal failure", "acute renal impairment", "sudden kidney failure"],
        abbreviations=["AKI"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RE-003",
        preferred_term="Proteinuria",
        soc="Renal and Urinary Disorders",
        synonyms=["protein in urine", "urinary protein", "urine protein positive"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RE-004",
        preferred_term="Haematuria",
        soc="Renal and Urinary Disorders",
        synonyms=["blood in urine", "bloody urine", "urinary blood"],
        abbreviations=[],
        spelling_variants=["hematuria"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RE-005",
        preferred_term="Urinary Tract Infection",
        soc="Renal and Urinary Disorders",
        synonyms=["bladder infection", "urine infection", "cystitis"],
        abbreviations=["UTI"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Skin and Subcutaneous Tissue Disorders  (CIL-SK-*)   5 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-SK-001",
        preferred_term="Alopecia",
        soc="Skin and Subcutaneous Tissue Disorders",
        synonyms=["hair loss", "hair thinning", "baldness", "hair shedding"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-SK-002",
        preferred_term="Rash",
        soc="Skin and Subcutaneous Tissue Disorders",
        synonyms=["skin rash", "cutaneous rash", "skin eruption", "dermatitis"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-SK-003",
        preferred_term="Dry Skin",
        soc="Skin and Subcutaneous Tissue Disorders",
        synonyms=["xerosis", "skin dryness", "xeroderma", "dry and flaky skin"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-SK-004",
        preferred_term="Pruritus",
        soc="Skin and Subcutaneous Tissue Disorders",
        synonyms=["itching", "itch", "skin itching", "generalised itch"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-SK-005",
        preferred_term="Palmar-Plantar Erythrodysaesthesia",
        soc="Skin and Subcutaneous Tissue Disorders",
        synonyms=["hand-foot syndrome", "hand-foot skin reaction", "hand foot syndrome"],
        abbreviations=["PPER", "HFS", "HFSR"],
        spelling_variants=["palmar plantar erythrodysesthesia"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Vascular Disorders  (CIL-VA-*)   3 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-VA-001",
        preferred_term="Hypertension",
        soc="Vascular Disorders",
        synonyms=["high blood pressure", "elevated blood pressure", "raised BP"],
        abbreviations=["high BP", "HTN"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-VA-002",
        preferred_term="Hypotension",
        soc="Vascular Disorders",
        synonyms=["low blood pressure", "decreased blood pressure"],
        abbreviations=["low BP"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-VA-003",
        preferred_term="Deep Vein Thrombosis",
        soc="Vascular Disorders",
        synonyms=["leg clot", "leg blood clot", "venous thrombosis in leg"],
        abbreviations=["DVT"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Investigations — lab findings  (CIL-LB-*)   5 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-LB-001",
        preferred_term="Elevated ALT",
        soc="Investigations",
        synonyms=["raised ALT", "high ALT", "ALT elevation", "alanine aminotransferase increased"],
        abbreviations=["ALT up", "raised LFTs"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-LB-002",
        preferred_term="Elevated AST",
        soc="Investigations",
        synonyms=["raised AST", "high AST", "AST elevation", "aspartate aminotransferase increased"],
        abbreviations=["AST up"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-LB-003",
        preferred_term="Hyponatraemia",
        soc="Investigations",
        synonyms=["low sodium", "low Na", "sodium deficiency", "decreased serum sodium"],
        abbreviations=["low Na+"],
        spelling_variants=["hyponatremia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-LB-004",
        preferred_term="Hypokalaemia",
        soc="Investigations",
        synonyms=["low potassium", "low K", "potassium deficiency", "decreased serum potassium"],
        abbreviations=["low K+"],
        spelling_variants=["hypokalemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-LB-005",
        preferred_term="Hyperglycaemia",
        soc="Investigations",
        synonyms=["high blood sugar", "elevated glucose", "elevated blood glucose", "raised blood sugar"],
        abbreviations=["high BG"],
        spelling_variants=["hyperglycemia"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Respiratory, Thoracic and Mediastinal Disorders  (CIL-RS-*)   3 terms
    # ===================================================================

    ClinicalTerm(
        term_id="CIL-RS-001",
        preferred_term="Dyspnoea",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["shortness of breath", "breathlessness", "difficulty breathing", "laboured breathing"],
        abbreviations=["SOB"],
        spelling_variants=["dyspnea"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RS-002",
        preferred_term="Cough",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["coughing", "persistent cough", "dry cough", "productive cough"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RS-003",
        preferred_term="Pneumonitis",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["lung inflammation", "radiation pneumonitis", "pulmonary inflammation"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # ===================================================================
    # Additional oncology AEs to reach 100 total
    # Covers: Metabolism, Cardiac, Infections + extras
    # ===================================================================

    # -- Metabolism and Nutrition Disorders (CIL-MN-*) --
    ClinicalTerm(
        term_id="CIL-MN-001",
        preferred_term="Dehydration",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["fluid depletion", "insufficient fluid intake", "volume depletion"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MN-002",
        preferred_term="Hypercalcaemia",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["high blood calcium", "elevated calcium", "raised serum calcium"],
        abbreviations=["high Ca"],
        spelling_variants=["hypercalcemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MN-003",
        preferred_term="Hypophosphataemia",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["low phosphate", "low phosphorus", "decreased serum phosphate"],
        abbreviations=["low PO4"],
        spelling_variants=["hypophosphatemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MN-004",
        preferred_term="Hypomagnesaemia",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["low magnesium", "decreased serum magnesium"],
        abbreviations=["low Mg"],
        spelling_variants=["hypomagnesemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-MN-005",
        preferred_term="Tumour Lysis Syndrome",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["tumour cell lysis", "metabolic emergency from tumour breakdown"],
        abbreviations=["TLS"],
        spelling_variants=["tumor lysis syndrome"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Cardiac Disorders (CIL-CD-*) --
    ClinicalTerm(
        term_id="CIL-CD-001",
        preferred_term="Cardiotoxicity",
        soc="Cardiac Disorders",
        synonyms=["cardiac toxicity", "heart toxicity", "drug-induced cardiomyopathy"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-CD-002",
        preferred_term="Atrial Fibrillation",
        soc="Cardiac Disorders",
        synonyms=["irregular heart rate", "irregular heartbeat", "atrial flutter"],
        abbreviations=["AF", "AFib"],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "'Atrial flutter' is a distinct arrhythmia from atrial fibrillation. Verbatims "
            "stating 'atrial flutter' should not be automatically coded to Atrial Fibrillation "
            "without coder review."
        ),
    ),
    ClinicalTerm(
        term_id="CIL-CD-003",
        preferred_term="Palpitations",
        soc="Cardiac Disorders",
        synonyms=["heart palpitations", "racing heart", "heart racing", "fluttering heart"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-CD-004",
        preferred_term="QT Prolongation",
        soc="Cardiac Disorders",
        synonyms=["prolonged QT interval", "QTc prolongation", "long QT"],
        abbreviations=["LQTS"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Infections and Infestations (CIL-IN-*) --
    ClinicalTerm(
        term_id="CIL-IN-001",
        preferred_term="Sepsis",
        soc="Infections and Infestations",
        synonyms=["systemic infection", "blood poisoning", "bacteraemia", "septicaemia"],
        abbreviations=[],
        spelling_variants=["septicemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-IN-002",
        preferred_term="Pneumonia",
        soc="Infections and Infestations",
        synonyms=["lung infection", "pulmonary infection", "chest infection"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-IN-003",
        preferred_term="Oral Candidiasis",
        soc="Infections and Infestations",
        synonyms=["thrush", "oral thrush", "oropharyngeal candidiasis", "fungal mouth infection"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-IN-004",
        preferred_term="COVID-19",
        soc="Infections and Infestations",
        synonyms=["SARS-CoV-2 infection", "coronavirus infection", "Covid infection"],
        abbreviations=["COVID", "COVID19"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- GI extras --
    ClinicalTerm(
        term_id="CIL-GI-016",
        preferred_term="Stomatitis",
        soc="Gastrointestinal Disorders",
        synonyms=["mouth inflammation", "aphthous stomatitis", "inflammation of mouth lining", "canker sores"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-SK-006",  # Relocated to GI SOC; legacy ID preserved for compatibility
        preferred_term="Xerostomia",
        soc="Gastrointestinal Disorders",
        synonyms=["dry mouth", "reduced saliva", "mouth dryness", "hyposalivation"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Respiratory extras --
    ClinicalTerm(
        term_id="CIL-SK-007",  # Relocated to Respiratory SOC; legacy ID preserved for compatibility
        preferred_term="Epistaxis",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["nosebleed", "nasal bleeding", "nose bleed", "nasal haemorrhage"],
        abbreviations=[],
        spelling_variants=["nasal hemorrhage"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-RS-004",
        preferred_term="Pleural Effusion",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["fluid around lung", "fluid on lung", "pleural fluid"],
        abbreviations=["PE"],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "Abbreviation 'PE' is shared with Pulmonary Embolism (CIL-AE-008). "
            "Do not auto-code 'PE' — always review the verbatim context."
        ),
    ),
    ClinicalTerm(
        term_id="CIL-RS-005",
        preferred_term="Pulmonary Embolism",
        soc="Respiratory, Thoracic and Mediastinal Disorders",
        synonyms=["clot in lung", "lung blood clot", "pulmonary thromboembolism"],
        abbreviations=["PE"],
        spelling_variants=[],
        ambiguous=True,
        ambiguity_note=(
            "Abbreviation 'PE' is also used for Pleural Effusion (CIL-RS-004) and "
            "is included as an abbreviation of CIL-AE-008 Thromboembolism. "
            "Review required for any verbatim containing only 'PE'."
        ),
    ),

    # -- Vascular extra --
    ClinicalTerm(
        term_id="CIL-VA-004",
        preferred_term="Flushing",
        soc="Vascular Disorders",
        synonyms=["facial flushing", "hot flushes", "hot flashes", "skin flushing"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Nervous system extras --
    ClinicalTerm(
        term_id="CIL-NS-008",
        preferred_term="Syncope",
        soc="Nervous System Disorders",
        synonyms=["fainting", "loss of consciousness", "blackout", "passing out"],
        abbreviations=[],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-NS-009",
        preferred_term="Paraesthesia",
        soc="Nervous System Disorders",
        synonyms=["pins and needles", "abnormal sensation", "prickling sensation"],
        abbreviations=[],
        spelling_variants=["paresthesia"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Investigation extras --
    ClinicalTerm(
        term_id="CIL-LB-006",
        preferred_term="Elevated Bilirubin",
        soc="Investigations",
        synonyms=["raised bilirubin", "hyperbilirubinaemia", "high bilirubin", "bilirubin elevated"],
        abbreviations=["bili up"],
        spelling_variants=["hyperbilirubinemia"],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-LB-007",
        preferred_term="Elevated Alkaline Phosphatase",
        soc="Investigations",
        synonyms=["alkaline phosphatase increased", "high alkaline phosphatase", "ALP elevation"],
        abbreviations=["ALP up", "raised ALP"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- GE extras --
    ClinicalTerm(
        term_id="CIL-GE-011",
        preferred_term="Injection Site Reaction",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["injection site pain", "injection site redness", "local site reaction"],
        abbreviations=["ISR"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
    ClinicalTerm(
        term_id="CIL-GE-012",
        preferred_term="Generalised Oedema",
        soc="General Disorders and Administration Site Conditions",
        synonyms=["widespread swelling", "total body oedema", "anasarca"],
        abbreviations=[],
        spelling_variants=["generalized edema", "generalised edema"],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Renal extra --
    ClinicalTerm(
        term_id="CIL-RE-006",
        preferred_term="Chronic Kidney Disease",
        soc="Renal and Urinary Disorders",
        synonyms=["chronic renal impairment", "chronic renal failure"],
        abbreviations=["CKD"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Blood extra --
    ClinicalTerm(
        term_id="CIL-AE-013",
        preferred_term="Disseminated Intravascular Coagulation",
        soc="Blood and Lymphatic System Disorders",
        synonyms=["consumptive coagulopathy", "clotting cascade activation"],
        abbreviations=["DIC"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Metabolism extra --
    ClinicalTerm(
        term_id="CIL-MN-006",
        preferred_term="Hypothyroidism",
        soc="Metabolism and Nutrition Disorders",
        synonyms=["underactive thyroid", "low thyroid function", "thyroid insufficiency"],
        abbreviations=["hypo thyroid"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Cardiac extra --
    ClinicalTerm(
        term_id="CIL-CD-005",
        preferred_term="Left Ventricular Dysfunction",
        soc="Cardiac Disorders",
        synonyms=["reduced LVEF", "decreased left ventricular function", "systolic dysfunction"],
        abbreviations=["LVD", "LVEF decrease"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),

    # -- Infection extra --
    ClinicalTerm(
        term_id="CIL-IN-005",
        preferred_term="Herpes Zoster Reactivation",
        soc="Infections and Infestations",
        synonyms=["shingles", "varicella zoster reactivation", "zoster infection"],
        abbreviations=["HZR"],
        spelling_variants=[],
        ambiguous=False,
        ambiguity_note="",
    ),
]


# ---------------------------------------------------------------------------
# Module-level dictionary instance
# ---------------------------------------------------------------------------

TERM_DICTIONARY: TermDictionary = TermDictionary(_TERMS_RAW)


# ---------------------------------------------------------------------------
# Convenience re-export
# ---------------------------------------------------------------------------

__all__ = [
    "ClinicalTerm",
    "TermDictionary",
    "TERM_DICTIONARY",
    "validate_dictionary",
    "DISCLAIMER_TEXT",
    "ALLOWED_SOCS",
]
