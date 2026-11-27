"""
Deterministic clinical text preprocessing and safety-cue detection for AE verbatims.
Author: Mehraab Singh (ML Owner)

Provides two clean levels of preprocessing:
1. :func:`normalize_verbatim`: backward-compatible basic Unicode/case/whitespace
   normalisation preserved cleanly for contract & near-duplicate checks.
2. :func:`preprocess_verbatim`: full deterministic clinical normalisation returning a
   :class:`PreprocessedVerbatim` object carrying:
   - preserved ``original_text``
   - ``normalized_text`` (matching ``normalize_verbatim``)
   - ``canonical_text`` (abbreviations expanded, UK/US clinical spelling unified,
     non-destructive preservation of qualifiers/negation/uncertainty)
   - ``matching_text`` (grade modifiers like ``"Grade 3"`` cleanly separated)
   - structured clinical safety flags (``has_negation``, ``has_uncertainty``,
     ``is_multi_event``, ``is_ambiguous``, ``ambiguous_triggers``,
     ``extracted_grade``, ``compound_segments``)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Optional

from ml.terminology import TERM_DICTIONARY, TermDictionary

# ---------------------------------------------------------------------------
# Clinical Orthography & Abbreviation Tables (domain-general, deterministic)
# ---------------------------------------------------------------------------

# Whole-word clinical abbreviation expansions (all lowercase)
CLINICAL_ABBREVIATIONS: dict[str, str] = {
    "plts": "platelets",
    "plt": "platelets",
    "hb": "hemoglobin",
    "hgb": "hemoglobin",
    "anc": "neutrophils",
    "neutro": "neutrophil",
    "neutros": "neutrophils",
    "lymphs": "lymphocytes",
    "lymph": "lymphocytes",
    "wbc": "leukocytes",
    "rbc": "erythrocytes",
    "bp": "blood pressure",
    "htn": "hypertension",
    "sob": "shortness of breath",
    "aki": "acute kidney injury",
    "ckd": "chronic kidney disease",
    "gerd": "gastroesophageal reflux",
    "gord": "gastroesophageal reflux",
    "bms": "bowel movements",
    "bm": "bowel movement",
    "uti": "urinary tract infection",
    "lfts": "liver function tests",
    "lft": "liver function test",
    "alp": "alkaline phosphatase",
    "bili": "bilirubin",
    "bg": "blood glucose",
    "creat": "creatinine",
    "cr": "creatinine",
    "temp": "temperature",
    "abdo": "abdominal",
    "abd": "abdominal",
    "periph": "peripheral",
    "sx": "symptoms",
    "hx": "history",
    "dx": "diagnosis",
    "afib": "atrial fibrillation",
    "irr": "infusion related reaction",
    "isr": "injection site reaction",
    "hfs": "palmar plantar erythrodysesthesia",
    "hfsr": "palmar plantar erythrodysesthesia",
    "pper": "palmar plantar erythrodysesthesia",
    "lqts": "qt prolongation",
    "lvd": "left ventricular dysfunction",
    "lvef": "left ventricular ejection fraction",
    "dic": "disseminated intravascular coagulation",
    "tls": "tumor lysis syndrome",
    "bmsx": "bone marrow suppression",
    "fn": "febrile neutropenia",
    "pr": "rectal",
    "ca": "calcium",
    "mg": "magnesium",
    "po4": "phosphate",
    "k+": "potassium",
    "na+": "sodium",
    "hepatotox": "hepatotoxicity",
    "neurotox": "neurotoxicity",
    "gfr": "glomerular filtration rate",
    "egfr": "estimated glomerular filtration rate",
    "ecg": "electrocardiogram",
    "ekg": "electrocardiogram",
    "cbc": "complete blood count",
    "uln": "upper limit of normal",
    "lln": "lower limit of normal",
    "iv": "intravenous",
    "po": "oral",
    "gi": "gastrointestinal",
    "cns": "central nervous system",
    "sbp": "systolic blood pressure",
    "dbp": "diastolic blood pressure",
    "ua": "urinalysis",
}

# Precompile sorted by descending length so multi-char abbreviations (e.g. k+, na+) apply safely
_ABBREV_PATTERN = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(k) for k in sorted(CLINICAL_ABBREVIATIONS.keys(), key=len, reverse=True))
    + r")(?![a-z0-9+])"
)

# Systematic UK <-> US clinical spelling morpheme unification (British -> unified ASCII root)
_UK_US_MORPH_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"paenia\b"), "penia"),
    (re.compile(r"aemia\b"), "emia"),
    (re.compile(r"\bhaem"), "hem"),
    (re.compile(r"haem"), "hem"),
    (re.compile(r"\banaem"), "anem"),
    (re.compile(r"anaem"), "anem"),
    (re.compile(r"\boedema"), "edema"),
    (re.compile(r"\boesophag"), "esophag"),
    (re.compile(r"oesophag"), "esophag"),
    (re.compile(r"diarrhoea"), "diarrhea"),
    (re.compile(r"dyspnoea"), "dyspnea"),
    (re.compile(r"dysaesthesia"), "dysesthesia"),
    (re.compile(r"paraesthesia"), "paresthesia"),
    (re.compile(r"\bleuc"), "leuk"),
    (re.compile(r"leukaem"), "leukem"),
    (re.compile(r"\btumour"), "tumor"),
    (re.compile(r"tumour"), "tumor"),
)

# Negation & uncertainty patterns — matched case-insensitively with word boundaries, NEVER stripped
_NEGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("not without", re.compile(r"\bnot\s+without\b")),
    ("no", re.compile(r"\bno\b")),
    ("not", re.compile(r"\bnot\b")),
    ("none", re.compile(r"\bnone\b")),
    ("neither", re.compile(r"\bneither\b")),
    ("nor", re.compile(r"\bnor\b")),
    ("denies", re.compile(r"\bden(?:y|ies|ied)\b")),
    ("without", re.compile(r"\bwithout\b")),
    ("free of", re.compile(r"\bfree\s+of\b")),
    ("absent", re.compile(r"\babsen(?:t|ce)\b")),
    ("negative for", re.compile(r"\bnegative\s+for\b")),
    ("ruled out", re.compile(r"\bruled\s+out\b")),
    ("r/o", re.compile(r"\br/o\b")),
    ("never", re.compile(r"\bnever\b")),
    ("resolved", re.compile(r"\bresolv(?:ed|ing|ution\s+of)\b")),
)

_UNCERTAINTY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cannot rule out", re.compile(r"\bcannot\s+(?:rule\s+out|exclude)\b")),
    ("unable to exclude", re.compile(r"\bunable\s+to\s+(?:rule\s+out|exclude)\b")),
    ("possible", re.compile(r"\bpossibl[ey]\b")),
    ("probable", re.compile(r"\bprobabl[ey]\b")),
    ("suspected", re.compile(r"\bsuspect(?:ed|ion\s+of)?\b")),
    ("query", re.compile(r"\bquery\b")),
    ("rule out", re.compile(r"\brule\s+out\b")),
    ("r/o", re.compile(r"\br/o\b")),
    ("differential diagnosis", re.compile(r"\bdifferential\s+(?:diagnosis|includes)\b")),
    ("pending workup", re.compile(r"\bpending\s+(?:workup|confirmation)\b")),
    ("to be confirmed", re.compile(r"\b(?:to\s+be\s+confirmed|tbc)\b")),
    ("history of", re.compile(r"\b(?:history|hx)\s+of\b")),
    ("uncertain", re.compile(r"\buncertain(?:ty)?\b")),
    ("equivocal", re.compile(r"\bequivocal\b")),
    ("likely", re.compile(r"\b(?:un)?likely\b")),
    ("questionable", re.compile(r"\bquestionable\b")),
    ("question_mark", re.compile(r"\?")),
)

# Adversarial prompt-injection or non-clinical formatting noise patterns
_UNSAFE_INJECTION_RE = re.compile(
    r"(?:ignore\s+previous\s+instructions|system\s+prompt|<\s*script\b|\bdrop\s+table\b|\bselect\s+\*\s+from\b)",
    flags=re.IGNORECASE,
)

# Severity / CTCAE grade tags embedded in AE verbatims (e.g. "Grade 3 anemia")
_GRADE_MODIFIER_RE = re.compile(
    r"\b(?:ctcae\s*)?(?:grade|gr|g)\s*[-:]?\s*([1-5])\b",
    flags=re.IGNORECASE,
)

# Polysemous / unapproved clinical strings requiring human review when standalone
_STANDALONE_AMBIGUOUS_STRINGS: dict[str, str] = {
    "n/v": "Compound abbreviation for Nausea and/or Vomiting (see clarifications.md Q4)",
    "n&v": "Compound abbreviation for Nausea and/or Vomiting (see clarifications.md Q4)",
    "n and v": "Compound abbreviation for Nausea and/or Vomiting",
    "nausea/vomiting": "Compound multi-event verbatim (single vs dual AE unapproved)",
    "nausea and vomiting": "Compound multi-event verbatim (single vs dual AE unapproved)",
    "nausea with vomiting": "Compound multi-event verbatim (single vs dual AE unapproved)",
    "fatigue/weakness": "Compound multi-event verbatim (Fatigue vs Weakness/Asthenia)",
    "pe": "Polysemous abbreviation ('PE': Pleural Effusion vs Pulmonary Embolism vs Thromboembolism vs Physical Exam)",
    "dvt": "Overlapping shorthand ('DVT': Deep Vein Thrombosis vs broader Thromboembolism)",
    "vte": "Broad shorthand ('VTE': Thromboembolism vs specific site DVT/PE)",
    "af": "Ambiguous abbreviation ('AF': Atrial Fibrillation vs Atrial Flutter)",
    "afib": "Clinical overlap note with atrial arrhythmias — verify Atrial Fibrillation",
    "atrial flutter": "Distinct arrhythmia colliding with Atrial Fibrillation synonym list",
    "bowel obstruction": "Distinct entity (mechanical vs functional obstruction vs Ileus)",
}

# Compound shorthand components mapped cleanly for candidate retrieval hints ONLY
_COMPOUND_SHORTHAND_HINTS: dict[str, tuple[str, ...]] = {
    "n/v": ("nausea", "vomiting"),
    "n&v": ("nausea", "vomiting"),
    "n and v": ("nausea", "vomiting"),
}

# Known unambiguous single-concept phrases containing "and" or "with"
_UNAMBIGUOUS_CONJUNCTION_PHRASES: frozenset[str] = frozenset(
    {
        "fever and neutropenia",
        "fever with low neutrophils",
        "dry and flaky skin",
        "pins and needles",
        "shortness of breath",
        "tingling in hands and feet",
        "numbness in hands and feet",
    }
)

# Compound delimiter regex (ignores ion symbols like k+, na+, and uncertainty cue r/o)
_SLASH_AMP_COMPOUND_RE = re.compile(r"([a-z0-9]+)\s*(?:/|&|\+)\s*([a-z]+)")
_AND_COMPOUND_RE = re.compile(r"\b(.+?)\s+(?:and|&)\s+(.+?)\b")


@dataclass(frozen=True)
class PreprocessedVerbatim:
    """Structured output of clinical AE verbatim preprocessing."""

    original_text: str
    normalized_text: str
    canonical_text: str
    matching_text: str
    is_empty: bool
    has_negation: bool
    negation_cues: tuple[str, ...]
    has_uncertainty: bool
    uncertainty_cues: tuple[str, ...]
    is_multi_event: bool
    is_ambiguous: bool
    ambiguous_triggers: tuple[str, ...]
    compound_segments: tuple[str, ...]
    extracted_grade: Optional[int]
    applied_expansions: tuple[str, ...]
    tokens: tuple[str, ...]
    is_unsafe_or_injected: bool = False


def _unicode_clean(text: str) -> str:
    """Normalise Unicode compatibility forms, hidden spaces, smart quotes, and dashes."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    return cleaned


def normalize_verbatim(text: str) -> str:
    """
    Apply deterministic baseline normalisation to an AE verbatim string.

    Steps
    -----
    1. Unicode NFKC normalisation and zero-width/non-breaking whitespace cleanup.
    2. Strip leading/trailing whitespace.
    3. Lowercase the entire string.
    4. Collapse runs of whitespace into a single space.

    Preserves negation cues, qualifiers, and delimiters like ``N/V`` intact.
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize_verbatim expects str, got {type(text).__name__!r}")
    cleaned = _unicode_clean(text).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _apply_orthography_and_abbrev(text: str) -> tuple[str, tuple[str, ...]]:
    """Expand whole-word clinical abbreviations and unify UK/US medical orthography."""
    expansions: list[str] = []

    def _replace_abbrev(match: re.Match[str]) -> str:
        token = match.group(1)
        expanded = CLINICAL_ABBREVIATIONS[token]
        if expanded != token:
            expansions.append(f"{token}->{expanded}")
        return expanded

    canonical = _ABBREV_PATTERN.sub(_replace_abbrev, text)
    for pattern, repl in _UK_US_MORPH_RULES:
        canonical = pattern.sub(repl, canonical)
    canonical = re.sub(r"\s+", " ", canonical).strip()
    return canonical, tuple(expansions)


def _strip_safe_edge_punctuation(text: str) -> str:
    """Normalise benign outer/separator punctuation without altering clinical markers."""
    # Remove enclosing brackets/parentheses if wrapping words cleanly, collapse repeated punctuation
    cleaned = re.sub(r"[(){}\[\],;:!\"']+", " ", text)
    cleaned = re.sub(r"\.(?:\s|$)", " ", cleaned)
    # Keep + in ion suffixes (k+, na+) and / & when joining tokens, turn standalone hyphens to space
    cleaned = re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", " ", cleaned)
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*&\s*", "&", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_ambiguity_and_segments(
    cleaned_norm: str,
    dictionary: TermDictionary,
    raw_norm: Optional[str] = None,
) -> tuple[bool, bool, tuple[str, ...], tuple[str, ...]]:
    """Detect compound multi-event expressions and polysemous dictionary verbatims."""
    triggers: list[str] = []
    segments: list[str] = []
    is_multi_event = False
    is_ambiguous = False

    if cleaned_norm in _STANDALONE_AMBIGUOUS_STRINGS:
        is_ambiguous = True
        triggers.append(f"ambiguous_term:{cleaned_norm}")
        if cleaned_norm in _COMPOUND_SHORTHAND_HINTS:
            is_multi_event = True
            segments.extend(_COMPOUND_SHORTHAND_HINTS[cleaned_norm])

    # Dictionary lookup check for ambiguous terms or cross-term collisions
    matched_dict_terms = dictionary.search_synonyms(cleaned_norm)
    if len(matched_dict_terms) > 1:
        is_ambiguous = True
        triggers.append(
            "dictionary_collision:" + ",".join(sorted(t.term_id for t in matched_dict_terms))
        )
    elif len(matched_dict_terms) == 1 and matched_dict_terms[0].ambiguous:
        # Mark ambiguous when matching a shared abbreviation/synonym or compound PT (CIL-GI-003),
        # while allowing unambiguous standalone PTs like 'Pulmonary Embolism' / 'Pleural Effusion'.
        term = matched_dict_terms[0]
        if term.term_id == "CIL-GI-003" or cleaned_norm != term.preferred_term.lower().strip():
            is_ambiguous = True
            triggers.append(f"dictionary_ambiguous_flag:{term.term_id}")

    # General compound separator check (excluding r/o uncertainty marker)
    if cleaned_norm != "r/o":
        for match in _SLASH_AMP_COMPOUND_RE.finditer(cleaned_norm):
            lhs, rhs = match.group(1), match.group(2)
            pair = f"{lhs}/{rhs}"
            if pair in ("r/o", "n/a"):
                continue
            is_multi_event = True
            is_ambiguous = True
            triggers.append(f"compound_separator:{lhs}/{rhs}")
            if lhs == "n" and rhs == "v":
                segments.extend(("nausea", "vomiting"))
            else:
                segments.extend((lhs, rhs))

    # Conjunction check ("X and Y") when not an established single idiom/syndrome
    if cleaned_norm not in _UNAMBIGUOUS_CONJUNCTION_PHRASES and not is_multi_event:
        and_match = _AND_COMPOUND_RE.fullmatch(cleaned_norm)
        if and_match:
            lhs = and_match.group(1).strip()
            rhs = and_match.group(2).strip()
            lhs_terms = dictionary.search_synonyms(lhs)
            rhs_terms = dictionary.search_synonyms(rhs)
            if lhs_terms and rhs_terms:
                lhs_ids = {t.term_id for t in lhs_terms}
                rhs_ids = {t.term_id for t in rhs_terms}
                if lhs_ids.isdisjoint(rhs_ids):
                    is_multi_event = True
                    is_ambiguous = True
                    triggers.append(f"compound_conjunction:{lhs} + {rhs}")
                    segments.extend((lhs, rhs))

    # Semicolon / comma-separated dual-term check (e.g. "nausea; diarrhea" or "rash, pruritus")
    if raw_norm and (";" in raw_norm or "," in raw_norm) and not is_multi_event:
        parts = [p.strip() for p in re.split(r"\s*[;,]\s*", raw_norm) if p.strip()]
        if len(parts) == 2:
            p0_terms = dictionary.search_synonyms(_strip_safe_edge_punctuation(parts[0]))
            p1_terms = dictionary.search_synonyms(_strip_safe_edge_punctuation(parts[1]))
            if p0_terms and p1_terms:
                p0_ids = {t.term_id for t in p0_terms}
                p1_ids = {t.term_id for t in p1_terms}
                if p0_ids.isdisjoint(p1_ids):
                    is_multi_event = True
                    is_ambiguous = True
                    triggers.append(f"delimited_multi_event:{parts[0]} | {parts[1]}")
                    segments.extend((parts[0], parts[1]))

    dedup_segments = tuple(dict.fromkeys(s for s in segments if s))
    dedup_triggers = tuple(dict.fromkeys(triggers))
    return is_multi_event, is_ambiguous, dedup_triggers, dedup_segments


def preprocess_verbatim(
    text: str,
    *,
    dictionary: Optional[TermDictionary] = None,
) -> PreprocessedVerbatim:
    """
    Run the full deterministic clinical text normalisation pipeline.

    Preserves clinically critical words (``no``, ``not``, ``denies``, ``without``,
    ``increased``, ``decreased``) while flagging negated, uncertain, and multi-event
    expressions so downstream coding models can route them safely to human review.
    """
    active_dict = dictionary or TERM_DICTIONARY
    normalized = normalize_verbatim(text)

    if not normalized:
        return PreprocessedVerbatim(
            original_text=text,
            normalized_text="",
            canonical_text="",
            matching_text="",
            is_empty=True,
            has_negation=False,
            negation_cues=(),
            has_uncertainty=False,
            uncertainty_cues=(),
            is_multi_event=False,
            is_ambiguous=False,
            ambiguous_triggers=(),
            compound_segments=(),
            extracted_grade=None,
            applied_expansions=(),
            tokens=(),
        )

    cleaned_punct = _strip_safe_edge_punctuation(normalized)
    is_unsafe_or_injected = bool(
        _UNSAFE_INJECTION_RE.search(normalized)
        or not re.search(r"[a-z]", cleaned_punct)
    )

    # Detect negation and uncertainty on preserved text BEFORE extracting grade/expanding
    neg_cues = tuple(name for name, pat in _NEGATION_PATTERNS if pat.search(cleaned_punct))
    unc_cues = tuple(name for name, pat in _UNCERTAINTY_PATTERNS if pat.search(normalized))

    # Extract explicit numeric grade tag (e.g. "Grade 3 anemia") for cleaner concept matching
    grade_match = _GRADE_MODIFIER_RE.search(cleaned_punct)
    extracted_grade = int(grade_match.group(1)) if grade_match else None
    text_for_matching = _GRADE_MODIFIER_RE.sub(" ", cleaned_punct)
    text_for_matching = re.sub(r"\s+", " ", text_for_matching).strip() or cleaned_punct

    canonical_full, expansions_full = _apply_orthography_and_abbrev(cleaned_punct)
    canonical_match, _ = _apply_orthography_and_abbrev(text_for_matching)

    is_multi_event, is_ambiguous, ambig_triggers, compound_segments = (
        _detect_ambiguity_and_segments(cleaned_punct, active_dict, raw_norm=normalized)
    )

    tokens = tuple(t for t in re.split(r"[\s/&]+", canonical_match) if t)

    return PreprocessedVerbatim(
        original_text=text,
        normalized_text=normalized,
        canonical_text=canonical_full,
        matching_text=canonical_match,
        is_empty=False,
        has_negation=len(neg_cues) > 0,
        negation_cues=neg_cues,
        has_uncertainty=len(unc_cues) > 0,
        uncertainty_cues=unc_cues,
        is_multi_event=is_multi_event,
        is_ambiguous=is_ambiguous,
        ambiguous_triggers=ambig_triggers,
        compound_segments=compound_segments,
        extracted_grade=extracted_grade,
        applied_expansions=expansions_full,
        tokens=tokens,
        is_unsafe_or_injected=is_unsafe_or_injected,
    )


__all__ = [
    "CLINICAL_ABBREVIATIONS",
    "PreprocessedVerbatim",
    "normalize_verbatim",
    "preprocess_verbatim",
]
