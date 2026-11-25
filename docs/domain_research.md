# RayzeBio CIL-Safety ML — Clinical & Regulatory Domain Research

| Field | Value |
|---|---|
| **Document ID** | CIL-DOC-RESEARCH-001 |
| **Date** | 2026-11-25 |
| **Author** | Mehraab Singh (ML Owner) |
| **Study Context** | RZ-SIM-001 (100% Fictional Synthetic Study) |
| **Status** | Reference Research — Distinguishes Sprint Requirements vs. Proposed Engineering Decisions |

> [!CAUTION]
> **Critical Compliance & Scope Disclaimers**
> 1. **Not MedDRA:** This project uses an **original, non-official, non-MedDRA-validated demonstration dictionary** (`services/cil-safety/ml/terminology/`). MedDRA is a licensed terminology maintained by MSSO/ICH and is intentionally excluded from this repository. Preferred Term (PT) and System Organ Class (SOC) concepts described below reflect general pharmacovigilance principles applied to our original demonstration dictionary.
> 2. **Not a Medical Device / Not for Clinical Use:** This software is a sprint prototype trained/evaluated solely on fictional synthetic data (`RZ-SIM-001`). It is **NOT** a validated Software as a Medical Device (SaMD), is **NOT** 21 CFR Part 11 validated, and must **NOT** be used for real patients, regulatory submissions, or clinical decision-making.
> 3. **Requirements vs. Proposals:** Every section explicitly separates **Official Sprint Requirements** from **Proposed Engineering Decisions** (many of which remain subject to lead developer sign-off in [`docs/clarifications.md`](clarifications.md)).

---

## Executive Summary & Distinction Matrix

| Area | Official Sprint Requirements | Proposed Engineering Decisions |
|---|---|---|
| **Data Model** | SDTM-style domains (`DM`, `EX`, `AE`, `LB`) with deterministic synthetic data (`RZ-SIM-001`, 120 subjects, seed `42`) | Exact column sets in `generator.py`, ISO 8601 `YYYY-MM` partial dates (~15% LB, ~10% AE), separate `ground_truth_metadata.json` |
| **Terminology** | Non-MedDRA original demonstration dictionary grouping clinical terms into PTs and SOCs | 90–100 `CIL-*` terms across 13 SOCs exported to `dictionary_data.json`; explicit `ambiguous` flags (`N/V`) |
| **AE Coding & HITL** | Automated verbatim normalisation/coding with confidence scoring and human-in-the-loop (HITL) review | Provisional thresholds `AUTO_CODE_THRESHOLD = 0.80` / `REVIEW_THRESHOLD = 0.60` (`StudyConfig`); RapidFuzz baseline → TF-IDF + LogReg |
| **Lab Grading** | NCI CTCAE v5.0–based grading for **Platelets, Neutrophils, Lymphocytes, Haemoglobin**; **Creatinine** flagged pending clarification | Canonical SI units (`10^9/L`, `g/dL`); Haemoglobin Grade 4 explicitly not graded; Grade `0` (`NORMAL`), `-1` (`UNKNOWN`), `-2` (`PENDING`) conventions |
| **Reconciliation & Audit** | Detect abnormal labs missing corresponding AEs (Tanmay owns engine); preserve GxP auditability; evaluate against full eligible severe labs | ±7-day temporal alignment window (provisional); non-imputation of partial dates with `partial_date=True` flag; service-owned reconciliation, timeline, & audit trail |

---

## 1. SDTM-Style Clinical Data (CDISC SDTMIG Principles)

### Domain Knowledge & Public Standard
The **Clinical Data Interchange Standards Consortium (CDISC) Study Data Tabulation Model (SDTM)** and its **Study Data Tabulation Model Implementation Guide (SDTMIG, e.g., v3.4)** define the global standard structure for organising human clinical trial tabulation datasets submitted to regulatory authorities such as the US FDA and Japan's PMDA (CDISC SDTMIG; NCI Enterprise Vocabulary Services [NCI EVS]).

Key CDISC SDTMIG structural principles:
- **General Observation Classes:** Domains belong to one of three core observation classes — **Interventions** (e.g., `EX`), **Events** (e.g., `AE`), and **Findings** (e.g., `LB`) — plus **Special-Purpose** domains (e.g., Demographics `DM`).
- **Standard Identifiers & Keys:** Every domain shares `STUDYID` (study identifier) and `USUBJID` (unique subject identifier across the entire study, avoiding cross-site ID collisions), plus a domain sequence number (`--SEQ`) for uniqueness within a subject.
- **Controlled Terminology & Traceability:** Variable metadata is documented via Define-XML, and dates use ISO 8601 character strings (`--DTC`) rather than numeric timestamps so partial dates remain lossless.
- **Raw Preservation vs. Analysis Imputation:** SDTM stores *collected/tabulated* data without statistical imputation; analysis-level imputation is deferred downstream to ADaM (Analysis Data Model).

### Sprint Mapping
- **Official Sprint Requirement:** Datasets follow an **SDTM-style** tabular layout (`DM`, `EX`, `AE`, `LB`) for fictional study `RZ-SIM-001` (120 subjects, 4 sites, 2 arms). They are **not** formally CDISC-validated or Pinnacle 21–certified CRT submissions.
- **Proposed Engineering Decision:** Keep input CSVs (`data/synthetic/*.csv`) strictly free of ground-truth leakage columns; store all planted anomaly labels and reconciliation gaps separately in `data/ground_truth/ground_truth_metadata.json`.

---

## 2. DM — Demographics Domain

### Domain Knowledge & Public Standard
Under CDISC SDTMIG, **DM (Demographics)** is a **Special-Purpose** domain containing exactly **one record per subject** (`USUBJID` is unique). It serves as the parent reference table linking all clinical observations and defines:
- `STUDYID`, `USUBJID`, `SITEID`, `COUNTRY`
- Subject baseline characteristics (`AGE`, `SEX`, `RACE`, etc.)
- Randomisation/treatment arm (`ARM` planned arm; `ACTARM` actual arm)
- `RFSTDTC` (Reference Start Date/Time — typically date of first study treatment exposure)

### Sprint Mapping
- **Official Sprint Requirement:** 120 fictional subjects across 4 sites (`SITE01` UK, `SITE02` USA, `SITE03` Germany, `SITE04` Australia; ~30 subjects/site) balanced 1:1 across two arms (`Ac-225 Investigational`, `n=60`; `Standard of Care`, `n=60`).
- **Proposed Engineering Decision:** `dm.csv` emits `STUDYID, USUBJID, SITEID, COUNTRY, AGE, SEX, ARM, RFSTDTC` where `USUBJID` follows `RZ-SIM-001-SITE0X-000N`, `AGE` spans 45–80, and `RFSTDTC` spans `2024-01-15` to `2024-06-30` (`services/cil-safety/ml/data_gen/generator.py`).

---

## 3. EX — Exposure Domain

### Domain Knowledge & Public Standard
In CDISC SDTMIG, **EX (Exposure)** falls under the **Interventions** observation class and records protocol-specified administrations of study treatment (`EXTRT`, `EXDOSE`, `EXDOSU`, `EXSTDTC`, `EXENDTC`, and cycle/visit context). Key safety linkage rule: `EXSTDTC` of Cycle 1 establishes the start of treatment-emergent observation (`RFSTDTC`) used to distinguish pre-treatment history from treatment-emergent adverse events (TEAEs).

### Sprint Mapping
- **Official Sprint Requirement:** Capture fictional exposure cycles for `Ac-225 Investigational` vs. `Standard of Care` without encoding or fabricating real clinical trial protocols.
- **Proposed Engineering Decision:**
  - `Ac-225 Investigational`: Fictional cycle interval ~56 days (8 weeks), up to 4 cycles (with ~20% dropout to 1–2 cycles), fictional activity dose `7500–8500 kBq/kg` explicitly stamped `DISCLAIMER = "FICTIONAL SIMULATION - NOT A CLINICAL PROTOCOL"`.
  - `Standard of Care`: `EXTRT = "Standard of Care (Non-Radiopharmaceutical)"`, `EXDOSE = None`, `EXDOSU = "N/A"`, `EXDOSE_KBQ_KG = None` so no real comparator drug regimen is invented (aligned with [`docs/clarifications.md`](clarifications.md) Q9).

---

## 4. AE — Adverse Events Domain

### Domain Knowledge & Public Standard
In CDISC SDTMIG, **AE (Adverse Events)** is an **Events** domain capturing untoward medical occurrences after informed consent. Standard core variables include:
- `AEVERBATIM` / `AETERM`: Raw reported event text as recorded by site investigators/coordinators
- `AEDECOD` / `AEBODSYS`: Standardised coded Preferred Term and System Organ Class (applied *after* verbatim coding)
- `AESTDTC` / `AEENDTC`: Event start and resolution dates (empty/null `AEENDTC` indicates an ongoing event)
- `AETOXGR`: Toxicity severity grade (typically 1–5 per CTCAE)
- `AESER`: Serious Adverse Event (SAE) flag (`Y` / `N`) per ICH E2A regulatory seriousness criteria (death, life-threatening, hospitalisation, disability, congenital anomaly, medically important) — **distinct from severity grade** (a Grade 2 event can be serious if hospitalised; a Grade 3 lab abnormality may be non-serious)
- `AEOUT`: Event outcome (`RECOVERED/RESOLVED`, `RECOVERING/RESOLVING`, `NOT RECOVERED/NOT RESOLVED`, `FATAL`)

### Sprint Mapping
- **Official Sprint Requirement:** `ae.csv` provides uncoded AE inputs (verbatims, dates, grade, seriousness, outcome) for ML coding and safety reconciliation.
- **Proposed Engineering Decision:** `ae.csv` contains **only** `STUDYID, USUBJID, AESEQ, AEVERBATIM, AESTDTC, AEENDTC, AETOXGR, AESER, AEOUT`. Ground-truth preferred terms, quality-issue tags, and planted reconciliation gaps are stripped from `ae.csv` and stored strictly in `data/ground_truth/ground_truth_metadata.json`. Seriousness (`AESER`) is stochastically correlated with `AETOXGR` rather than deterministically equal to `AETOXGR >= 3`.

---

## 5. LB — Laboratory Test Results Domain

### Domain Knowledge & Public Standard
In CDISC SDTMIG, **LB (Laboratory Test Results)** is a **Findings** domain capturing clinical chemistry, haematology, and urinalysis measurements. Standard best practice distinguishes:
- **Original / Reported values** (`LBORRES`, `LBORRESU`, `LBORNRLO`, `LBORNRHI`) as received from local or central laboratories
- **Standardised values** (`LBSTRESN`, `LBSTRESU`, `LBSTNRLO`, `LBSTNRHI`) normalised to uniform study units for cross-site comparison and automated toxicity grading
- **Collection date** (`LBDTC`)

### Sprint Mapping
- **Official Sprint Requirement:** Support the **5 required analytes**: **Platelets**, **Neutrophils**, **Lymphocytes**, **Haemoglobin**, and **Creatinine**, handling mixed laboratory units cleanly.
- **Proposed Engineering Decision:** `lb.csv` intentionally mimics unnormalised site-reported inputs (`STUDYID, USUBJID, LBSEQ, LBTEST, LBRESN, LBUNIT, LBSTNRLO, LBSTNRHI, LBDTC`) where `LBUNIT` includes alternate valid units (`10^3/µL`, `/µL`, `g/L`) with `LBRESN`, `LBSTNRLO`, and `LBSTNRHI` scaled consistently. The ML `lab/` layer normalises reported units into canonical units before CTCAE grading.

---

## 6. Adverse-Event Verbatims

### Domain Knowledge & Public Standard
An **adverse-event verbatim** (`AETERM` / `AEVERBATIM`) is the unstructured free-text description entered by clinical site personnel on an electronic Case Report Form (eCRF). Real-world verbatims exhibit high linguistic noise:
- **Spelling variation:** British vs. American orthography (`thrombocytopaenia` vs. `thrombocytopenia`, `anaemia` vs. `anemia`, `diarrhoea` vs. `diarrhea`) and typographical errors (`neutropnea`, `fatige`, `diarhea`).
- **Clinical abbreviations & shorthand:** `low plts`, `low ANC`, `FN` (febrile neutropenia), `N/V` (nausea and vomiting), `PE` (pulmonary embolism vs. pleural effusion vs. physical exam).
- **Lay & descriptive phrasing:** `tiredness`, `loose stools`, `feeling nauseous`, `mouth sores`, `tingling in hands`.
- **Embedded modifiers & formatting artifacts:** Leading/trailing whitespace, ALL-CAPS (`FATIGUE`), or embedded severity (`Grade 3 anemia`).
- **Compound / multi-event strings:** Two distinct medical concepts in one verbatim field (`N/V`, `fatigue/weakness`), which pharmacovigilance rules (e.g., ICH MedDRA Points to Consider) typically require splitting or flagging for clinician review rather than silently dropping one event.

### Sprint Mapping
- **Official Sprint Requirement:** Synthetic AEs must incorporate realistic verbatim noise (typos, spelling variants, abbreviations, casing, whitespace, and ambiguous multi-event entries) to stress-test preprocessing and coding.
- **Proposed Engineering Decision:** Basic preprocessing (`services/cil-safety/ml/preprocessing/`) normalises whitespace and casing cleanly without destroying clinically meaningful abbreviation tokens before RapidFuzz / TF-IDF matching; ambiguous multi-event verbatims (`N/V`) are flagged `ReviewStatus.AMBIGUOUS` (`is_ambiguous=True`) rather than auto-splitting silently.

---

## 7. Preferred Clinical Terms (PT Concept)

### Domain Knowledge & Public Standard
In clinical safety coding hierarchies, a **Preferred Term (PT)** represents a single, distinct, unambiguous medical concept (sign, symptom, diagnosis, or abnormal investigation) to which noisy verbatim variations are standardised. Standardising `"low plts"`, `"thrombocytopaenia"`, and `"decreased platelet count"` to a single PT enables accurate incidence counts across sites and arms.

### Sprint Mapping
- **Official Sprint Requirement:** Do **NOT** include or redistribute proprietary MedDRA terms or 8-digit MedDRA codes. Use an **original, non-official demonstration dictionary** using internal identifiers (`CIL-*`).
- **Proposed Engineering Decision:** `services/cil-safety/ml/terminology/dictionary.py` curates ~90–100 original `ClinicalTerm` entries with `CIL-*` identifiers, each owning non-overlapping `synonyms`, `abbreviations`, and `spelling_variants`, with `is_official_meddra = False` enforced by `validate_dictionary()`.

---

## 8. System Organ Classes (SOC Concept)

### Domain Knowledge & Public Standard
A **System Organ Class (SOC)** is the highest grouping level in clinical safety dictionaries, organising Preferred Terms by anatomical system, aetiology, or purpose (e.g., *Blood and Lymphatic System Disorders*, *Gastrointestinal Disorders*, *Investigations*, *Renal and Urinary Disorders*). Grouping PTs by SOC lets safety teams monitor organ-specific toxicity profiles — critical for targeted radioligand therapies like Ac-225 (e.g., haematologic myelosuppression, xerostomia/salivary gland effects, renal toxicity).

Note an important clinical coding distinction: **diagnostic/clinical disorders** (e.g., *Thrombocytopenia* in *Blood and Lymphatic System Disorders*) are distinguished from **abnormal laboratory test findings** (e.g., *Platelet count decreased* in *Investigations*), and anatomical location governs classification (e.g., *Xerostomia* belongs in *Gastrointestinal Disorders*, *Epistaxis* in *Respiratory, Thoracic and Mediastinal Disorders*).

### Sprint Mapping
- **Official Sprint Requirement:** Organise original demonstration PTs into clinically coherent SOCs for aggregate safety review.
- **Proposed Engineering Decision:** Our dictionary defines `13` `ALLOWED_SOCS`, validated programmatically in `dictionary.py`, ensuring organ-accurate assignments across all 90–100 terms.

---

## 9. NCI CTCAE v5.0 Toxicity Grading

### Domain Knowledge & Public Standard
The **National Cancer Institute Common Terminology Criteria for Adverse Events (NCI CTCAE v5.0, published November 27, 2017)** is the standard severity grading system in oncology trials ([NCI CTEP](https://dctd.cancer.gov/)). CTCAE defines Grades 1 (Mild) through 5 (Death). For laboratory haematologic parameters, grading compares the normalised measurement against either **LLN** (Lower Limit of Normal) or absolute thresholds:

| Analyte (CTCAE v5.0 Term) | Canonical Unit | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|
| **Platelets** (*Platelet count decreased*) | `10^9/L` (≡ `10^3/µL`) | `<LLN – 75.0` | `<75.0 – 50.0` | `<50.0 – 25.0` | `<25.0` |
| **Neutrophils** (*Neutrophil count decreased* / ANC) | `10^9/L` | `<LLN – 1.5` | `<1.5 – 1.0` | `<1.0 – 0.5` | `<0.5` |
| **Lymphocytes** (*Lymphocyte count decreased*) | `10^9/L` | `<LLN – 0.8` | `<0.8 – 0.5` | `<0.5 – 0.2` | `<0.2` |
| **Haemoglobin** (*Anemia*) | `g/dL` | `<LLN – 10.0` | `<10.0 – 8.0` | `<8.0`; transfusion indicated | Life-threatening consequences; urgent intervention indicated *(no numeric cutoff)* |
| **Creatinine** (*Creatinine increased*) | `mg/dL` or `µmol/L` | `>ULN – 1.5 × ULN` *(or >1.5–2.0 × baseline in acute kidney injury)* | `>1.5 – 3.0 × ULN` | `>3.0 – 6.0 × ULN` | `>6.0 × ULN` |

*(Note: NCI published CTCAE v6.0 subsequently, shifting certain thresholds; this sprint strictly targets **CTCAE v5.0**.)*

### Sprint Mapping
- **Official Sprint Requirement:** Deterministic rule-based CTCAE v5.0 grading for **Platelets, Neutrophils, Lymphocytes, and Haemoglobin**. **Creatinine grading is explicitly PENDING clarification** (do not guess or hardcode baseline vs. ULN rules without domain sign-off).
- **Proposed Engineering Decision** (`services/cil-safety/ml/lab/interface.py`):
  - **Haemoglobin Grade 4** is **not graded in this sprint** (`"GRADE_4": None`) because CTCAE v5.0 Grade 4 Anemia depends on clinical judgement (*life-threatening consequences*), not a lab number alone; any value `< 8.0 g/dL` yields Grade 3 with a clinical-review note.
  - **Grade `0` (`CTCAEGrade.NORMAL`)** represents `value >= LLN` as a proposed convention (pending clinical confirmation).
  - **Grade `-1` (`CTCAEGrade.UNKNOWN`)** handles unsupported units or contradictory LLNs; **Grade `-2` (`CTCAEGrade.PENDING`)** with `pending_clarification=True` is returned for all **Creatinine** inputs until [`docs/clarifications.md`](clarifications.md) Q1 is resolved.

---

## 10. Clinical Laboratory Measurement Units (UCUM Conversions)

### Domain Knowledge & Public Standard
The **Unified Code for Units of Measure (UCUM)**, maintained by the Regenstrief Institute ([ucum.org](https://ucum.org)), provides unambiguous machine-readable unit codes for HL7/FHIR, LOINC, and clinical trial laboratory normalisation. Multi-site trials frequently receive identical analytes in different SI vs. conventional units:

| Analyte Group | Source Unit (`LBUNIT`) | Canonical Target Unit | Exact Conversion Factor | Example (`Source → Canonical`) |
|---|---|---|---|---|
| **Platelets / Neutrophils / Lymphocytes** | `10^9/L` | `10^9/L` | `× 1.0` | `150.0 10^9/L → 150.0 10^9/L` |
| **Platelets / Neutrophils / Lymphocytes** | `10^3/µL` (≡ `K/µL`) | `10^9/L` | `× 1.0` (numerically identical: $10^3 / 10^{-6}\text{ L} = 10^9/\text{L}$) | `75.0 10^3/µL → 75.0 10^9/L` |
| **Platelets / Neutrophils / Lymphocytes** | `/µL` (≡ `cells/mm^3`) | `10^9/L` | `× 0.001` ($\div 1000.0$) | `45,000 /µL → 45.0 10^9/L` |
| **Haemoglobin** | `g/dL` | `g/dL` | `× 1.0` | `9.2 g/dL → 9.2 g/dL` |
| **Haemoglobin** | `g/L` | `g/dL` | `× 0.1` ($\div 10.0$) | `75.0 g/L → 7.5 g/dL` |
| **Creatinine** *(reference only)* | `µmol/L` ↔ `mg/dL` | **PENDING** | `µmol/L ÷ 88.4 = mg/dL` (molar mass 113.12 g/mol) | `88.4 µmol/L ↔ 1.0 mg/dL` |

**Critical safety rule:** Both the numeric measurement (`LBRESN`) **and** the site-specific reference bounds (`LBSTNRLO`, `LBSTNRHI`) must be converted using the exact same factor; applying a unit conversion to `LBRESN` without scaling `LBSTNRLO` triggers false Grade 1 or contradictory LLN flags. Unsupported/incompatible units (e.g., `g/L` reported for Platelets) must never be silently coerced — they must fail safely with `unit_supported=False` and `CTCAEGrade.UNKNOWN`.

### Sprint Mapping
- **Official Sprint Requirement:** Safely normalise mixed-unit lab inputs before grading without altering original reported data.
- **Proposed Engineering Decision:** Preserve `original_value` and `original_unit` in `LabNormalisationResult`, support `10^9/L`, `10^3/µL`, `/µL`, `g/dL`, `g/L` (with `µmol/L` documented for Creatinine pending Q1), and flag incompatible units or contradictory LLNs as `CTCAEGrade.UNKNOWN`.

---

## 11. Partial Clinical Dates (ISO 8601 & Non-Imputation)

### Domain Knowledge & Public Standard
Under **CDISC SDTMIG** and **ISO 8601**, incomplete clinical dates are represented by right-truncation of the calendar string (`YYYY-MM-DD` → `YYYY-MM` or `YYYY`) and stored as character strings:
- **Non-Imputation Rule in Tabulation (SDTM):** Missing day or month components must **never** be silently back-filled with synthetic defaults (e.g., turning `"2024-03"` into `"2024-03-01"`) in raw/tabulation records, because false precision corrupts temporal attribution and treatment-emergent flags.
- **Analysis Boundary:** Whenever conservative windowing or interval matching is performed during safety screening, any match relying on a partial date must be explicitly flagged so human reviewers can verify chronology against source records.

### Sprint Mapping
- **Official Sprint Requirement:** Handle partial `YYYY-MM` dates gracefully during AE–LB safety reconciliation without silent day-1 imputation.
- **Proposed Engineering Decision** (`docs/clarifications.md` Q2–Q3):
  - Partial `YYYY-MM` dates match inclusively across the full calendar month (`2024-03-01` through `2024-03-31`) when checking overlap with an AE window, and emit `partial_date=True` on the reconciliation output.
  - Ongoing AEs (`AEENDTC` empty/null) are flagged `ongoing_ae=True` and bounded by a provisional configurable lookforward cap (e.g., 90 days) pending lead developer confirmation.

---

## 12. Clinical Safety Reconciliation (AE vs. Lab Alignment)

### Domain Knowledge & Public Standard
**Safety reconciliation** cross-checks the clinical **Adverse Event (`AE`)** database against **Laboratory (`LB`)** findings (as well as Exposure `EX` and SAE databases) to detect unreported or inconsistently documented toxicities. In Phase I oncology trials (especially myelosuppressive or radiopharmaceutical therapies such as Ac-225), a Grade 3 or Grade 4 haematologic laboratory abnormality (e.g., Platelets `< 25 × 10^9/L` or Neutrophils `< 0.5 × 10^9/L`) without a temporally aligned AE record represents a potential **protocol/GCP reporting gap** requiring data-management query resolution and medical monitor review.

Key alignment axes:
1. **Clinical Alignment:** Mapping abnormal analyte → expected AE concepts (e.g., Platelets low → *Thrombocytopenia* / *Platelet count decreased*; Neutrophils low → *Neutropenia* / *Febrile Neutropenia*; Haemoglobin low → *Anaemia*).
2. **Temporal Alignment:** Checking whether an aligned AE overlaps `LBDTC ± window_days` (handling partial dates and ongoing AEs explicitly).
3. **Severity Concordance:** Flagging cases where a Grade 4 lab abnormality has only a Grade 1 AE or no SAE evaluation.

### Sprint Mapping
- **Official Sprint Requirement & Ownership:** Tanmay (Service Owner) owns and implements the safety reconciliation engine, timeline API, and review queue; Mehraab (ML Owner) supplies normalised/CTCAE-graded lab outputs, AE coding predictions, synthetic data, and reconciliation evaluation criteria (`ReconciliationEvalCriteria` in `services/cil-safety/ml/evaluation/plan.py`) evaluating precision/recall across **all eligible severe laboratory results** in `lb.csv` (not merely the 45 planted cases) without ever exposing `ground_truth_metadata.json` as model input.
- **Proposed Engineering Decision:** Default temporal alignment window of `±7 days` around `LBDTC`, surfacing unexplained Grade ≥ 3 (and configurable Grade ≥ 2 sensitivity tier) abnormalities in Tanmay's service layer rather than auto-creating AE records.

---

## 13. Human-in-the-Loop (HITL) Medical Coding

### Domain Knowledge & Public Standard
Regulatory expectation across pharmacovigilance and clinical data management is that **human qualified personnel remain accountable** for medical coding and safety case assessment. Automation serves as **decision support**, not autonomous clinical judgement.

A central operational risk in HITL workflows is **automation bias / rubber-stamping** — reviewers clicking "Approve" blindly when presented with a single pre-filled model suggestion. Evidence-based HITL safeguards include:
- **Calibrated Confidence Triage:** Only auto-code when validated top-1 accuracy at the chosen threshold satisfies a strict precision floor (proposed ≥ 95% on locked validation); route uncertain cases to `REVIEW_REQUIRED`.
- **Ambiguity & Conflict Surfacing:** Compound or ambiguous verbatims (`N/V`, `PE`, `DVT`) bypass auto-coding (`ReviewStatus.AMBIGUOUS`) and display multiple ranked candidates (`top_candidates`) with rationale rather than forcing a single default selection.
- **Independent Verification in Evaluation:** AI-suggested labels (`is_ai_generated=True`) must never be treated as ground truth without independent human review and adjudication (see [`docs/annotation_guidelines.md`](annotation_guidelines.md)).

### Sprint Mapping
- **Official Sprint Requirement:** Confidence-based triage separating high-confidence suggestions from cases needing CDM review; explicit flagging of ambiguous verbatims.
- **Proposed Engineering Decision:** Five-state `ReviewStatus` enum (`AUTO_CODED`, `REVIEW_REQUIRED`, `AMBIGUOUS`, `CONFLICT`, `PENDING`) with provisional thresholds `0.80` / `0.60` calibrated solely on the `VALIDATION` split.

---

## 14. GxP Auditability (FDA 21 CFR Part 11 & ICH E6(R2)/E6(R3))

### Domain Knowledge & Public Standard
Clinical trial computerised systems handling regulated safety data operate under **GxP** standards, anchored by:
- **FDA 21 CFR Part 11** ([21 CFR Part 11, eCFR / FDA Guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/part-11-electronic-records-electronic-signatures-scope-and-application)): Requires secure, computer-generated, time-stamped **audit trails** (§11.10(e)) capturing creation, modification, or deletion without obscuring prior entries ("who, what, when, and why"), alongside system validation, authority checks (RBAC), and record retention.
- **ICH E6 Good Clinical Practice — E6(R2) & E6(R3)** ([ICH Efficacy Guidelines](https://www.ich.org/page/efficacy-guidelines)): ICH E6(R2) (2016) reinforced computerised system validation and risk-based quality management; **ICH E6(R3)** (Principles & Annex 1 adopted Jan 2025; Annex 2 finalised Jun 2026) modernises data governance across the entire data lifecycle, requiring **ALCOA+** integrity (*Attributable, Legible, Contemporaneous, Original, Accurate*, plus *Complete, Consistent, Enduring, Available*) and immutable, routinely reviewable audit trails.

### Sprint Mapping
- **Official Sprint Requirement:** Maintain traceable metadata on every ML output (model version, normalised input, candidates, confidence, review flag, timestamp) so the FastAPI service can persist an immutable audit trail.
- **Proposed Engineering Decision:** Strict separation of concerns — **ML Layer** returns immutable metadata (`model_version`, `processed_at`, `top_candidates`, `review_status`, `review_reason`, `disclaimer`) in `AECodingResult` / `LabGradeResult`; **Service Layer (Tanmay)** owns RBAC, persistence, UTC timestamping, human reviewer identity, override reason capture, and immutable audit tables.

---

## Public References

1. **CDISC SDTM & SDTMIG (v3.4 / v4.0):** Clinical Data Interchange Standards Consortium — *Study Data Tabulation Model Implementation Guide*. Available via [cdisc.org](https://www.cdisc.org/standards/foundational/sdtmig).
2. **NCI CTCAE v5.0:** National Cancer Institute, Cancer Therapy Evaluation Program (CTEP) — *Common Terminology Criteria for Adverse Events (CTCAE) Version 5.0* (Nov 27, 2017). Available via [dctd.cancer.gov](https://dctd.cancer.gov/) / [ctep.cancer.gov](https://ctep.cancer.gov/protocolDevelopment/electronic_applications/ctc.htm).
3. **UCUM Specification:** Regenstrief Institute — *The Unified Code for Units of Measure (UCUM)*. Available at [ucum.org](https://ucum.org).
4. **FDA 21 CFR Part 11:** U.S. Food and Drug Administration — *Electronic Records; Electronic Signatures* (21 CFR Part 11, §11.10(e) Audit Trails) & *Scope and Application Guidance*. Available via [fda.gov](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/part-11-electronic-records-electronic-signatures-scope-and-application).
5. **ICH E6(R2) & E6(R3) GCP:** International Council for Harmonisation — *Guideline for Good Clinical Practice E6(R2) / E6(R3)*. Available via [ich.org](https://www.ich.org/page/efficacy-guidelines).
6. **ISO 8601:** International Organization for Standardization — *Date and time — Representations for information interchange* (as profiled by CDISC SDTMIG `--DTC` partial date conventions).
