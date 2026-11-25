# RayzeBio CIL-Safety ML Component — Initial Design Note

| Field | Value |
|---|---|
| **Date** | 2026-11-25 |
| **Author** | Mehraab Singh (ML Owner) |
| **Status** | ⚠️ DRAFT — Proposed decisions, not approved company requirements |
| **Study ID** | RZ-SIM-001 |
| **Version** | 0.2 (Phase 2 Aligned) |

---

> [!IMPORTANT]
> This document describes proposed architecture and design decisions for the RayzeBio CIL-Safety ML component within the fictional synthetic study **RZ-SIM-001**. Nothing here represents approved company policy, regulatory guidance, or production-ready software. All subjects, data, and terminology are entirely fictional.
>
> For detailed clinical/regulatory background see [`docs/domain_research.md`](domain_research.md); for split/leakage/annotation procedures see [`docs/annotation_guidelines.md`](annotation_guidelines.md); for open domain questions see [`docs/clarifications.md`](clarifications.md).

---

## 1. Business Objective

RayzeBio's clinical data management team requires automated assistance in detecting safety signals and coding adverse events (AEs) during Phase I oncology trials. The key goals are:

- **AE Coding Automation**: Translate free-text verbatim adverse event descriptions into standardised preferred clinical terms (PT) with associated confidence scores, enabling CDMs to focus human review effort on ambiguous or low-confidence cases.
- **Safety Signal Detection**: Identify potential gaps between abnormal laboratory findings and absent AE records (reconciliation), surfacing cases where a severe lab abnormality lacks a temporally and clinically aligned AE report.
- **Audit Traceability**: Maintain a full audit trail of ML coding decisions for GxP compliance (FDA 21 CFR Part 11 / ICH E6 concepts), distinguishing auto-coded from human-reviewed records.

---

## 2. Clinical Problem

In Phase I oncology trials, adverse event verbatims are recorded by site staff in free text. Manual coding of these verbatims into a standardised terminology (a dictionary of preferred terms grouped by System Organ Class, SOC) is:

- **Slow**: A single CDM can take several hours per batch of AE records.
- **Error-prone**: Spelling variations, clinical abbreviations, typos, and site-specific phrasing lead to inconsistent coding.
- **Bottlenecked**: Medical monitors and safety teams cannot review safety signals until coding and lab-AE reconciliation are complete.

For Ac-225 investigational therapies, haematologic and renal toxicities are of particular interest and must be coded accurately and quickly. Missing or delayed coding can delay dose-modification decisions.

---

## 3. Intended Users

| Role | Responsibility | Interaction with System |
|---|---|---|
| Clinical Data Manager (CDM) | Codes AEs, resolves queries | Reviews ML suggestions; approves or overrides |
| Safety Review Team | Reviews aggregate safety signals | Monitors review queue; reviews reconciliation gaps |
| Medical Monitor | Clinical oversight of safety | Receives summary reports; escalates signals |

---

## 4. User Story

> *"As a Clinical Data Manager, I want verbatim adverse events to be automatically coded with confidence scores so that I can focus my human review effort on ambiguous or uncertain cases, reducing end-of-visit coding time from hours to minutes."*

**Acceptance Criteria (proposed):**

- System returns top-1 and up to top-3 coding candidates (`TermCandidate`) for each verbatim.
- Each candidate carries a similarity `score` and calibrated `confidence` in `[0.0, 1.0]`.
- If `confidence < AUTO_CODE_THRESHOLD` (provisional `0.80`, pending calibration/approval), the record is flagged `REVIEW_REQUIRED`.
- Compound/polysemous verbatims (`N/V`, `PE`, `DVT`) are flagged `AMBIGUOUS` (`is_ambiguous = True`) for human review.
- All ML metadata (`model_version`, `processed_at`, `top_candidates`, `review_status`) is returned for audit persistence by the service layer.

---

## 5. Synthetic Study Scope

| Field | Value |
|---|---|
| **Study ID** | `RZ-SIM-001` |
| **Status** | Fully fictional — no real patients, no real clinical data |
| **Subjects** | 120 fictional subjects across 4 sites (`SITE01` UK, `SITE02` USA, `SITE03` Germany, `SITE04` Australia; 30/site) |
| **Arms** | `Ac-225 Investigational` (n=60) · `Standard of Care` (n=60) |
| **Seed** | `42` (deterministic, call-order-independent generation) |
| **Data Standard** | SDTM-style domain structure (`DM`, `EX`, `AE`, `LB`) — not formally validated CDISC CRT |
| **Terminology** | Original demonstration dictionary (100 terms across 13 SOCs) — **NOT MedDRA** (see §10) |

---

## 6. Proposed System Architecture

```mermaid
flowchart TD
    U["Clinical Data Manager / Safety Team"] --> API["FastAPI Service, API Contracts & RBAC\n(Tanmay — Service Owner)"]
    API --> ML["ML Layer\n(Mehraab — ML Owner)"]
    ML --> PRE["Text Preprocessor"]
    ML --> AEC["AE Coding & Confidence Scoring"]
    ML --> LG["Lab Unit Conversion & CTCAE Grading"]
    AEC --> DICT["Terminology Dictionary\n(Original — Non-MedDRA)"]
    API --> REC["Reconciliation Engine & Timeline API\n(Tanmay — Service Owner)"]
    REC --> ML
    REC --> RQ["Review Queue & Audit DB\n(Tanmay — Service Owner)"]
    API --> DB["Persistence + Audit + Summary APIs\n(Tanmay — Service Owner)"]

    style ML fill:#e8f4f8
    style API fill:#f8f4e8
    style REC fill:#f8f4e8
    style DICT fill:#e8f8e8
```

**Data flow:**

1. CDM or Safety Reviewer submits an AE verbatim, lab record, or reconciliation query via Tanmay's FastAPI service.
2. The service authenticates/authorises the request (RBAC) and invokes Mehraab's local Python ML package for text normalisation, AE coding (`AECodingResult`), or lab unit conversion + CTCAE grading (`LabGradeResult`).
3. Tanmay's **Reconciliation Engine** consumes Mehraab's coded AEs and normalised/graded laboratory results to detect unexplained abnormal laboratory findings (`REVIEW_REQUIRED` / reconciliation gap items), and Tanmay's service owns patient timeline and summary endpoints.
4. The service wraps responses in `ServiceEnvelope` (`{success, data, error, meta}`), persists decisions with an immutable GxP audit log, and routes flagged items to Tanmay's Review Queue API.

---

## 7. ML Component Boundaries

**ML layer owns (Mehraab Singh — ML Owner, under `services/cil-safety/ml/`):**

| Component | Description |
|---|---|
| `config/` | Study constants (`STUDY_ID="RZ-SIM-001"`, `DEFAULT_SEED=42`) & Pydantic v2 `StudyConfig` |
| `data_gen/` | Deterministic synthetic SDTM-style generator (`generator.py`, `run_generator.py`) with isolated ground-truth metadata |
| `terminology/` | Original non-MedDRA AE/SOC dictionary (`dictionary.py`, `dictionary_data.json`), loader & integrity validator |
| `preprocessing/` | Text normalisation (`normalize_verbatim`: strip, lowercase, whitespace collapse; Day 3 adds expansion/spell correction) |
| `ae_coding/` | Pydantic v2 contracts (`interface.py`); Day 3 adds RapidFuzz, TF-IDF + LogReg coding engine & confidence scoring |
| `models/` | Trained model artefacts (TF-IDF vectoriser, LogReg classifier, confidence scorer — Day 3+) |
| `lab/` | Pydantic v2 lab schemas (`interface.py`); Day 3 adds deterministic laboratory unit conversion & CTCAE toxicity grading |
| `evaluation/` | Split policy (`plan.py`), `rapidfuzz` leakage checks, `annotation_template.csv`, `ReconciliationEvalCriteria`, & model card |

**ML layer does NOT own:** FastAPI endpoints, finalized HTTP API contracts, authentication/RBAC, database persistence, audit infrastructure, **reconciliation engine**, patient timeline, summary endpoints, review queue API, or Docker/Docker Compose integration. These belong strictly to Tanmay (Service Owner).

---

## 8. Service Component Boundaries

**Service layer owns (Tanmay — Service Owner):**

| Component | Description |
|---|---|
| FastAPI application & API contracts | HTTP routing, middleware, error handling, and finalized OpenAPI/contract schemas under `/api/v1/ai/cil-safety` |
| Auth + RBAC | JWT/session authentication and role-based access control |
| Database persistence | Storage for DM/EX/AE/LB records, coding outputs, lab grades, and review queue state |
| **Reconciliation engine** | Cross-checking coded AEs against Mehraab's normalised/graded labs to detect safety gaps |
| Patient timeline & summary endpoints | Subject-level longitudinal timelines and aggregate safety summary APIs |
| Audit infrastructure | GxP traceability: who coded/overrode/reconciled what, when, with model version & rationale |
| Review Queue API | Routing `REVIEW_REQUIRED` / `AMBIGUOUS` / reconciliation gap items to CDM review workflows |
| Docker & Docker Compose | Containerisation and shared multi-service `docker-compose.yml` integration |

**Shared responsibility:** Integration tests and peer code reviews across both team members. The ML layer is imported as a local Python package (`from ml...`); there is no inter-service HTTP hop between ML and service. See [`docs/handoff.md`](handoff.md) §12 & §15.

---

## 9. Data Generation Approach

Synthetic datasets are generated deterministically by `services/cil-safety/ml/data_gen/generator.py` (`run_generator.py`, `--seed 42`) and written to `data/synthetic/` (gitignored; 8-row sample fixtures live in `data/fixtures/`):

| Domain | File | Columns & Scope |
|---|---|---|
| `DM` | `data/synthetic/dm.csv` | 120 fictional subjects (`STUDYID, USUBJID, SITEID, COUNTRY, AGE, SEX, ARM, RFSTDTC`) |
| `EX` | `data/synthetic/ex.csv` | Fictional exposure cycles (`STUDYID, USUBJID, EXSEQ, EXTRT, EXDOSE, EXDOSU, EXDOSE_KBQ_KG, EXSTDTC, EXCYCL, DISCLAIMER`); SoC uses `EXDOSE=null`, `EXDOSU="N/A"` |
| `AE` | `data/synthetic/ae.csv` | Adverse event inputs (`STUDYID, USUBJID, AESEQ, AEVERBATIM, AESTDTC, AEENDTC, AETOXGR, AESER, AEOUT`) — **zero leakage columns** |
| `LB` | `data/synthetic/lb.csv` | Laboratory inputs (`STUDYID, USUBJID, LBSEQ, LBTEST, LBRESN, LBUNIT, LBSTNRLO, LBSTNRHI, LBDTC`) — mixed units scaled consistently, **zero leakage columns** |

**Strict Ground-Truth Separation:** All 15 planted reconciliation gaps, 45 planted severe lab abnormalities, `AE` ground-truth `CIL-*` labels, ambiguous verbatim markers, mixed-unit records, and partial-date indices are written exclusively to `data/ground_truth/ground_truth_metadata.json`. This file is **PROTECTED** (gitignored) and must never be used as a model input or training feature.

---

## 10. Medical Terminology Approach

> [!WARNING]
> This project does **NOT** use MedDRA (Medical Dictionary for Regulatory Activities). MedDRA is a licensed product and cannot be bundled in this repository. All terminology in this project is an **original, non-official demonstration dictionary** created solely for ML sprint development and evaluation.

The original dictionary (`services/cil-safety/ml/terminology/dictionary.py` and `dictionary_data.json`) contains **100 original preferred terms** (within the 90–100 sprint target) organised across **13 System Organ Classes (SOCs)** relevant to oncology and Ac-225 therapy (haematologic, GI, renal, general disorders, investigations, respiratory, skin, vascular, nervous, musculoskeletal, metabolism, cardiac, infections). Every entry carries `is_official_meddra = False` and internal `CIL-*` identifiers (`validate_dictionary()` enforces uniqueness, zero self-duplicates, and zero non-ambiguous cross-term collisions).

---

## 11. Baseline ML Approaches

| Approach | Status | Description |
|---|---|---|
| **RapidFuzz fuzzy matching** | 🔲 Day 3 Engine | Token/edit-distance scoring against all `CIL-*` lookup strings; fast interpretable baseline |
| **TF-IDF + Logistic Regression** | 🔲 Day 3+ | Character n-gram TF-IDF features; trained on human-verified `TRAIN` verbatim–PT pairs |
| **Semantic embedding model** | 🔲 Future | Sentence transformer for semantic similarity; excluded for sprint scope (see §16) |

The fuzzy baseline establishes an interpretable Day 3 floor; TF-IDF + LogReg adds coverage for multi-word descriptions and morphological variants that string matching misses.

---

## 12. Confidence-Based Review

The ML layer returns a `top_1_confidence` score in `[0.0, 1.0]` and a `ReviewStatus` enum value (`ml/ae_coding/interface.py`):

| Condition | `review_status` |
|---|---|
| `confidence >= AUTO_CODE_THRESHOLD` and unambiguous | `AUTO_CODED` |
| `confidence < AUTO_CODE_THRESHOLD` (below threshold) | `REVIEW_REQUIRED` |
| Ambiguous compound/polysemous verbatim (`N/V`, `PE`, `DVT`) | `AMBIGUOUS` |
| Contradictory high-scoring candidates | `CONFLICT` |
| Not yet processed | `PENDING` |

**Confidence threshold:** `AUTO_CODE_THRESHOLD = 0.80` (`REVIEW_THRESHOLD = 0.60`) in `services/cil-safety/ml/config/__init__.py` is **PROVISIONAL PENDING APPROVAL** and will be calibrated exclusively on the `VALIDATION` split to achieve `top-1 accuracy >= 0.95` (see [`docs/clarifications.md`](clarifications.md) Q5 and [`docs/annotation_guidelines.md`](annotation_guidelines.md)).

---

## 13. Lab Grading Approach

The `services/cil-safety/ml/lab/` module defines unit normalisation (`10^9/L`, `10^3/µL`, `/µL`, `g/dL`, `g/L`, and `µmol/L` documented) and deterministic **NCI CTCAE v5.0**–based grading rules for the **5 required analytes** (rule-based, not ML-based; see [`docs/domain_research.md`](domain_research.md) §9–10):

| Parameter (`AnalyteType`) | Reference Range (Canonical Unit) | Supported Alternate Units | CTCAE v5.0 Grade Logic (Canonical Units) |
|---|---|---|---|
| **Platelets** | `150.0–400.0 × 10⁹/L` (`10^9/L`) | `10^3/µL` (`×1.0`), `/µL` (`×0.001`) | Grade 1: `< LLN – 75.0`; Grade 2: `< 75.0 – 50.0`; Grade 3: `< 50.0 – 25.0`; Grade 4: `< 25.0` |
| **Neutrophils** | `1.8–7.5 × 10⁹/L` (`10^9/L`) | `10^3/µL` (`×1.0`), `/µL` (`×0.001`) | Grade 1: `< LLN – 1.5`; Grade 2: `< 1.5 – 1.0`; Grade 3: `< 1.0 – 0.5`; Grade 4: `< 0.5` |
| **Lymphocytes** | `1.0–4.8 × 10⁹/L` (`10^9/L`) | `10^3/µL` (`×1.0`), `/µL` (`×0.001`) | Grade 1: `< LLN – 0.8`; Grade 2: `< 0.8 – 0.5`; Grade 3: `< 0.5 – 0.2`; Grade 4: `< 0.2` |
| **Haemoglobin** | `12.0–17.5 g/dL` (`g/dL`) | `g/L` (`×0.1`) | Grade 1: `< LLN – 10.0`; Grade 2: `< 10.0 – 8.0`; Grade 3: `< 8.0`; **Grade 4: explicitly NOT graded in this sprint** (clinical judgement criteria, no numeric cutoff) |
| **Creatinine** | `60.0–110.0 µmol/L` in synthetic LB (canonical unit TBD) | `µmol/L`, `mg/dL` documented | ⚠️ **PENDING CLARIFICATION** — returns `CTCAEGrade.PENDING` (`-2`) & `pending_clarification=True` until Q1 resolved |

**Additional Grading Conventions (`lab/interface.py`):**
- `CTCAEGrade.NORMAL (0)`: Normalised value `>= LLN` (provisional convention pending approval).
- `CTCAEGrade.UNKNOWN (-1)`: Unsupported unit (`unit_supported=False`) or missing/contradictory LLN (`contradictory_lln=True`, e.g., Platelets `LLN < 75.0`).
- `CTCAEGrade.PENDING (-2)`: Creatinine rules pending confirmation of baseline vs. ULN cutoffs and canonical unit (`docs/clarifications.md` Q1).

---

## 14. Reconciliation & Evaluation Approach

**Ownership:** Tanmay (Service Owner) owns and implements the **Reconciliation Engine** inside `cil-safety`. Mehraab (ML Owner) supplies the normalised/CTCAE-graded lab outputs (`LabGradeResult`), coded AE outputs (`AECodingResult`), synthetic test data (`dm.csv`, `ex.csv`, `ae.csv`, `lb.csv`), and the **Reconciliation Evaluation Design** (`ReconciliationEvalCriteria` in `services/cil-safety/ml/evaluation/plan.py`).

**Expected reconciliation & evaluation workflow:**

1. Mehraab's `lab/` layer normalises every `LB` record from `LBUNIT` to canonical units and assigns its `CTCAEGrade`.
2. Tanmay's reconciliation engine inspects **all** eligible abnormal lab findings (primary target `Grade >= 3` across Platelets, Neutrophils, Lymphocytes, Haemoglobin; configurable sensitivity tier `Grade >= 2`; Creatinine excluded while `PENDING`) and searches `ae.csv` for clinically aligned AEs for the same `USUBJID` within `± gap_window_days` (provisional default: `7` days), applying non-imputation partial-date matching and ongoing AE rules (`docs/clarifications.md` Q2–Q3).
3. Unexplained abnormal findings are surfaced to Tanmay's Review Queue and Patient Timeline APIs.
4. **Full-denominator evaluation design:** Mehraab's evaluation harness scores Tanmay's engine across **all eligible severe laboratory results** in `lb.csv` (accounting for both the `45` planted severe cases — `15` gaps + `30` matched — and any incidental abnormal labs flagged by the grade threshold), computing precision, recall, and F1 without ever exposing `ground_truth_metadata.json` as an input.

---

## 15. Evaluation Methodology

Defined in `services/cil-safety/ml/evaluation/plan.py` and [`docs/annotation_guidelines.md`](annotation_guidelines.md):

| Component | Approach |
|---|---|
| **Split Policy** | `TRAIN` (~60%), `VALIDATION` (~20% for threshold selection only), `TEST_LOCKED` (~20%, **>= 300 genuinely hand-labelled verbatims**); `AWAITING_ANNOTATION` excluded |
| **Human Verification Gate** | `is_human_verified=True` mandatory for `TEST_LOCKED`; AI-proposed labels (`is_ai_generated=True`) never qualify without independent human review & adjudication by Mehraab & Tanmay |
| **Leakage Prevention** | `detect_near_duplicates()` & `validate_split_integrity()` via `rapidfuzz` (`NEAR_DUPLICATE_THRESHOLD = 0.90`) block train/val/test and dictionary-string contamination |
| **Primary Metrics** | Top-1 accuracy (target `>= 0.95` at `AUTO_CODED` threshold); Top-3 accuracy (target `>= 0.98`) |
| **Secondary Metrics** | Per-class F1, auto-coding coverage (target `>= 0.70`), human-review rate (`<= 0.30`), reconciliation precision/recall |
| **Reporting** | `evaluation/` module outputs metrics cleanly from verified splits |

---

## 16. Alternatives Considered

| Alternative | Reason Excluded |
|---|---|
| **MedDRA** | Licensed proprietary product — cannot be distributed; replaced with original non-MedDRA `CIL-*` dictionary |
| **GPT-4 / External LLM API** | Paid external API; data-governance/privacy constraints for clinical context; excluded for sprint scope |
| **Rule-only coding** | Insufficient robustness across typos, lay phrasing, and clinical abbreviations |
| **spaCy NER** | Extra binary/model dependency complexity; deferred beyond sprint scope |
| **Sentence transformers** | No local GPU; latency/model packaging overhead; deferred to future sprint |

---

## 17. Technical Trade-offs

| Decision | Trade-off |
|---|---|
| **RapidFuzz over exact match** | +Coverage of typos/British-American variants; −May over-match unrelated short tokens if threshold is too low |
| **TF-IDF character n-grams** | +Handles morphological variation; −Loses deeper clinical semantics |
| **Deterministic CTCAE lab grading** | +Transparent, auditable, zero drift; −Cannot grade clinical-judgement criteria (e.g., Haemoglobin Grade 4) |
| **Original non-MedDRA dictionary (100 terms)** | +Zero licensing risk, fast iteration; −Limited clinical breadth vs. full regulatory terminologies |
| **Fixed random seed (`42`)** | +100% deterministic local regeneration without committing CSVs; −Single synthetic draw unless multi-seed eval added |
| **Python 3.11.18 `.venv` (via `uv`)** | +Exact compliance with sprint Python 3.11 requirement while avoiding global system Python (`3.9.6`) modification; −Requires activating `.venv` |

---

## 18. Data Privacy and Safety Constraints

> [!CAUTION]
> No real patient data may be used in this project under any circumstances. All data is entirely fictional and generated programmatically.

- **No real patients**: All 120 subjects (`RZ-SIM-001-SITE0X-000N`) and measurements are fictional.
- **No MedDRA data**: Dictionary uses original `CIL-*` terms (`is_official_meddra = False`); no proprietary MedDRA files or codes exist in the repo.
- **No remote push**: Private project — never push to any remote host.
- **GxP traceability**: ML outputs carry `model_version`, `processed_at`, `top_candidates`, `review_status`, and `disclaimer`; Tanmay's service owns persistent immutable audit logs.
- **Ground truth protection**: `data/ground_truth/` is gitignored and strictly isolated from model training/features.
- **PDFs / secrets**: Never committed; excluded via `.gitignore`.

---

## 19. Related Documents & Pending Domain Clarifications

- **Domain & Regulatory Research:** [`docs/domain_research.md`](domain_research.md)
- **Annotation & Leakage Prevention Workflow:** [`docs/annotation_guidelines.md`](annotation_guidelines.md)
- **Pending Domain Clarifications:** [`docs/clarifications.md`](clarifications.md)
- **Service Handoff Document:** [`docs/handoff.md`](handoff.md)

Key open items in [`docs/clarifications.md`](clarifications.md):
- **Q1:** Creatinine CTCAE reference logic (fold-over-baseline vs. ULN) & canonical unit (`mg/dL` vs. `µmol/L`)
- **Q2–Q3:** Partial `YYYY-MM` date overlap rules & ongoing AE (`AEENDTC=""`) lookforward window
- **Q4:** Single vs. dual AE record creation for compound verbatims (`N/V`)
- **Q5:** Confidence threshold (`0.80` provisional) & per-SOC configurability

---

## 20. Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Original dictionary (100 terms across 13 SOCs) | Out-of-dictionary verbatims cannot be coded automatically | Route to `REVIEW_REQUIRED`; expand dictionary from `TRAIN` error analysis only |
| No semantic embedding model yet | Paraphrastic variants (e.g., `"feeling sick"` vs. `"Nausea"`) rely on synonym coverage / n-grams | TF-IDF + LogReg on verified `TRAIN` pairs in Day 3; embeddings in future sprint |
| Creatinine grading pending | Incomplete renal toxicity lab grading | Returns `CTCAEGrade.PENDING (-2)` with `pending_clarification=True` until Q1 resolved |
| Haemoglobin Grade 4 not graded | Severe anaemia `< 8.0 g/dL` caps at Grade 3 | Rationale flags clinical review / transfusion check; aligns with CTCAE v5.0 non-numeric Grade 4 |
| Local `.venv` vs. system Python | System `python3` is `3.9.6` (incompatible with `>=3.11` requirement) | Installed **Python 3.11.18** via `uv` into project-local `.venv`; system Python left untouched |
| Confidence threshold provisional (`0.80`) | `AUTO_CODED` / `REVIEW_REQUIRED` cutoff not yet empirically calibrated | Calibrate solely on verified `VALIDATION` split in Day 3 |

---

*End of Design Note — v0.2 DRAFT*
