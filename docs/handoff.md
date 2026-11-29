# CIL-Safety ML Component — Handoff Document

**Branch:** `feature/ml-foundation` (foundation, terminology, interfaces, docs) + `feature/synthetic-clinical-data` (synthetic generator, reference fixtures, full verification suite)  
**Author:** Mehraab Singh (ML Owner)  
**Date:** 2026-11-25  
**Recipient:** Tanmay (Service Owner)

> [!IMPORTANT]
> This is the ML-to-Service handoff document. It describes everything Tanmay needs to build and integrate the FastAPI service layer against the ML package. Do not overwrite this file's historical context; append dated sections when updating in future sprints.

---

## 1. Completed Tasks (Day 1 & Day 2)

| # | Task | Status |
|---|---|---|
| 1 | Repository layout flattened at repo root (`/Users/mehraabsingh/Desktop/CIL(TEAMB)/`) | ✅ Done |
| 2 | `.gitignore` updated (ignores `data/synthetic/*.csv`, `data/ground_truth/`, `.venv/`, `*.pdf`, `.env*`; tracks `data/fixtures/` & `ml-proposed-contracts/fixtures/`) | ✅ Done |
| 3 | **Python `3.11.18`** `.venv` created via `uv` with pinned ML dependencies (`requirements.txt`, `pyproject.toml`) | ✅ Done |
| 4 | `StudyConfig` (Pydantic v2) & `RZ-SIM-001` constants in `services/cil-safety/ml/config/__init__.py` | ✅ Done |
| 5 | Synthetic SDTM-style generator (`generator.py`, `run_generator.py`) + 8-row reference fixtures (`data/fixtures/sample_*.csv`) | ✅ Done |
| 6 | Strict ground-truth separation (`ae.csv` / `lb.csv` free of leakage columns; ground truth in `data/ground_truth/ground_truth_metadata.json`) | ✅ Done |
| 7 | Original non-MedDRA demonstration dictionary (`100` `CIL-*` terms across `13` SOCs) exported to `dictionary_data.json` & validated | ✅ Done |
| 8 | Pydantic v2 proposed ML-to-Service contracts (`ml/ae_coding/interface.py`, `ml/lab/interface.py`) & validated fixtures (`ml-proposed-contracts/fixtures/`) | ✅ Done |
| 9 | Basic verbatim normalisation (`ml/preprocessing/__init__.py`) | ✅ Done |
| 10 | Evaluation split policy, `rapidfuzz` leakage prevention, `check_locked_test_readiness()`, & `ReconciliationEvalCriteria` (`plan.py`), plus `annotation_template.csv` | ✅ Done |
| 11 | Documentation complete: `design_note.md`, `domain_research.md`, `annotation_guidelines.md`, `clarifications.md`, `handoff.md`, `data/README.md`, `README_ML.md` | ✅ Done |
| 12 | `pytest` verification suite across Python `3.11.18` (**33 passed, 0 failed, 0 skipped**, **97%** coverage across `test_clinical_data_generator.py`, `test_terminology_dictionary.py`, `test_interfaces_and_evaluation.py`) | ✅ Done |

---

## 2. Files Added & Layout

```
.
├── .gitignore
├── contracts/
│   └── README.md                          # Shared coordinator-owned finalized contracts dir
├── data/
│   ├── README.md                          # Git tracking & deterministic regeneration policy
│   ├── fixtures/                          # TRACKED in git — 8-row sample reference CSVs
│   │   ├── .gitkeep
│   │   ├── sample_ae.csv
│   │   ├── sample_dm.csv
│   │   ├── sample_ex.csv
│   │   └── sample_lb.csv
│   ├── ground_truth/                      # GITIGNORED — protected metadata, regenerate locally
│   │   ├── .gitkeep
│   │   └── ground_truth_metadata.json
│   └── synthetic/                         # GITIGNORED — full generated CSVs, regenerate locally
│       ├── .gitkeep
│       ├── ae.csv
│       ├── dm.csv
│       ├── ex.csv
│       └── lb.csv
├── docs/
│   ├── annotation_guidelines.md           # Team (Mehraab & Tanmay) annotation & leakage rules
│   ├── clarifications.md                  # Open domain/lead-dev questions (Q1–Q10)
│   ├── design_note.md                     # Initial ML Design Note (v0.2)
│   ├── domain_research.md                 # Clinical & regulatory domain research (14 topics)
│   └── handoff.md                         # This file
├── ml-proposed-contracts/
│   ├── README.md                          # Proposed fixture disclaimer (NOT final API contracts)
│   └── fixtures/                          # TRACKED in git — Pydantic-validated JSON examples
│       ├── .gitkeep
│       ├── ae_coding_examples.json
│       └── lab_grading_examples.json
├── services/cil-safety/
│   ├── README_ML.md                       # ML developer setup guide
│   └── ml/
│       ├── __init__.py
│       ├── ae_coding/
│       │   ├── __init__.py
│       │   └── interface.py               # ★ Proposed Pydantic v2 AE coding & envelope schemas
│       ├── config/__init__.py             # Study constants & Pydantic v2 StudyConfig
│       ├── data_gen/
│       │   ├── __init__.py
│       │   ├── generator.py               # Deterministic SDTM-style synthetic generator
│       │   └── run_generator.py           # CLI entry point
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── annotation_template.csv    # Human annotation staging template
│       │   └── plan.py                    # Split policy & RapidFuzz leakage/integrity checks
│       ├── lab/
│       │   ├── __init__.py
│       │   └── interface.py               # ★ Proposed Pydantic v2 lab unit conversion & CTCAE schemas
│       ├── models/__init__.py             # Placeholder for Day 3 trained models
│       ├── preprocessing/__init__.py      # Basic verbatim normalisation (normalize_verbatim)
│       ├── terminology/
│       │   ├── __init__.py
│       │   ├── dictionary.py              # Original non-MedDRA dictionary (100 terms, 13 SOCs)
│       │   └── dictionary_data.json       # Exported JSON snapshot of TERM_DICTIONARY
│       └── tests/
│           ├── __init__.py
│           ├── conftest.py                # Adds services/cil-safety to sys.path; shared fixtures
│           ├── test_clinical_data_generator.py    # Generator, fixture, & ground-truth tests
│           ├── test_interfaces_and_evaluation.py  # Pydantic contract, preprocessing, & split tests
│           └── test_terminology_dictionary.py     # Dictionary integrity & lookup tests
├── docker-compose.yml                     # Provisional Tanmay-owned service stub
├── pyproject.toml                         # Build metadata & pytest config (`requires-python = ">=3.11,<3.12"`)
└── requirements.txt                       # Exact Python 3.11.18 ML pip freeze
```

> [!NOTE]
> `services/cil-safety/ml/` is the ML Python package root. Tanmay's FastAPI service should live under `services/cil-safety/api/` (or `services/cil-safety/app/`) and import `ml` as a local Python package — no inter-service HTTP call is needed.

---

## 3. Dataset Locations

| File | Records (`--seed 42`) | Git Status | Description |
|---|---|---|---|
| `data/synthetic/dm.csv` | `120` rows | Gitignored | Demographics — fictional subjects, sites, arm assignment, age, sex, `RFSTDTC` |
| `data/synthetic/ex.csv` | `421` rows | Gitignored | Exposure — cycles, fictional Ac-225 doses vs. SoC placeholders |
| `data/synthetic/ae.csv` | `611` rows | Gitignored | Adverse events — noisy verbatim text, start/end dates (some partial/ongoing), grade, seriousness, outcome |
| `data/synthetic/lb.csv` | `2,400` rows | Gitignored | Lab results — 5 analytes × 4 timepoints across 120 subjects, mixed units scaled consistently, ~15% partial dates |
| `data/fixtures/sample_*.csv` | `8` rows each | **Tracked** | Reference sample fixtures (`sample_dm.csv`, `sample_ex.csv`, `sample_ae.csv`, `sample_lb.csv`) |
| `data/ground_truth/ground_truth_metadata.json` | — | Gitignored | **PROTECTED** — 15 planted gaps, 45 planted severe LB abnormals (`eligible_lb_abnormals_summary`: 0 incidental G3+, 5 incidental G2), 611 `ae_ground_truth_labels`, 31 `ambiguous_verbatims`, 244 `mixed_unit_records`, 461 `partial_dates`. **Do NOT use as model input.** |

> [!CAUTION]
> `data/synthetic/*.csv` and `data/ground_truth/` are gitignored. Regenerate locally with `--seed 42` (see §4). **Never commit real patient data.**

---

## 4. Dataset Generation Command

Run from the repository root with `.venv` active:

```bash
cd "/Users/mehraabsingh/Desktop/CIL(TEAMB)"
source .venv/bin/activate

# Generate full synthetic domains + ground_truth_metadata.json
python services/cil-safety/ml/data_gen/run_generator.py --seed 42 --output-dir data/synthetic

# Optional: also refresh 8-row sample_*.csv reference fixtures
python services/cil-safety/ml/data_gen/run_generator.py --seed 42 --output-dir data/synthetic --fixtures-dir data/fixtures
```

Default paths: `--output-dir` defaults to `data/synthetic`, and `--ground-truth-dir` defaults to the sibling `data/ground_truth/` directory.

---

## 5. Data Schemas (Verified Against `generator.py`)

### 5.1 `DM` — Demographics (`data/synthetic/dm.csv`)

| Column | Type | Nulls Allowed | Description |
|---|---|---|---|
| `STUDYID` | `str` | No | Fixed `"RZ-SIM-001"` |
| `USUBJID` | `str` | No | Unique subject ID, e.g. `"RZ-SIM-001-SITE01-0001"` |
| `SITEID` | `str` | No | `"SITE01"`, `"SITE02"`, `"SITE03"`, `"SITE04"` (30 subjects each) |
| `COUNTRY` | `str` | No | `"UK"`, `"USA"`, `"Germany"`, `"Australia"` |
| `AGE` | `int` | No | Fictional age `45–80` |
| `SEX` | `str` | No | `"M"` or `"F"` |
| `ARM` | `str` | No | `"Ac-225 Investigational"` (60) or `"Standard of Care"` (60) |
| `RFSTDTC` | `str` | No | Reference start date (`YYYY-MM-DD`, `2024-01-15` to `2024-06-30`) |

### 5.2 `EX` — Exposure (`data/synthetic/ex.csv`)

| Column | Type | Nulls Allowed | Description |
|---|---|---|---|
| `STUDYID` | `str` | No | Fixed `"RZ-SIM-001"` |
| `USUBJID` | `str` | No | Subject ID (FK → `DM`) |
| `EXSEQ` | `int` | No | Global sequential exposure ID |
| `EXTRT` | `str` | No | `"RZ-SIM-IMP-001 (Ac-225 Investigational)"` or `"Standard of Care (Non-Radiopharmaceutical)"` |
| `EXDOSE` | `float \| None` | Yes (SoC) | Fictional dose (`7500.0–8500.0`) for Ac-225; empty/null for SoC |
| `EXDOSU` | `str` | No (in CSV) | `"kBq/kg"` for Ac-225; literal `"N/A"` in CSV for SoC *(Note: pass `keep_default_na=False` in pandas if preserving `"N/A"`)* |
| `EXDOSE_KBQ_KG` | `float \| None` | Yes (SoC) | Same as `EXDOSE` for Ac-225; empty/null for SoC |
| `EXSTDTC` | `str` | No | Cycle dose date (`YYYY-MM-DD`; Cycle 1 equals `RFSTDTC`) |
| `EXCYCL` | `int` | No | Cycle number (`1–4`; ~20% subject dropout after cycles 1–2) |
| `DISCLAIMER` | `str` | No | `"FICTIONAL SIMULATION - NOT A CLINICAL PROTOCOL"` on every row |

### 5.3 `AE` — Adverse Events (`data/synthetic/ae.csv`)

> [!NOTE]
> `ae.csv` contains **strictly SDTM-style input columns** — there are **no** coded PT/SOC columns, quality flags, or planted-gap markers in `ae.csv`. Ground-truth `CIL-*` labels and the 15 planted gaps live solely in `data/ground_truth/ground_truth_metadata.json`.

| Column | Type | Nulls Allowed | Description |
|---|---|---|---|
| `STUDYID` | `str` | No | Fixed `"RZ-SIM-001"` |
| `USUBJID` | `str` | No | Subject ID (FK → `DM`) |
| `AESEQ` | `int` | No | Global sequential AE ID (`1–611`) |
| `AEVERBATIM` | `str` | No | Noisy free-text verbatim (typos, UK/US variants, abbreviations, casing, whitespace, `N/V`) |
| `AESTDTC` | `str` | No | AE start date (`YYYY-MM-DD`, or ~9% partial `YYYY-MM`) |
| `AEENDTC` | `str \| None` | Yes (~10%) | AE end date (`YYYY-MM-DD`, partial `YYYY-MM`, or empty `""` for ongoing AEs) |
| `AETOXGR` | `int` | No | Toxicity grade `1–4` |
| `AESER` | `str` | No | Serious flag `"Y"` or `"N"` (grade-correlated, not deterministically `AETOXGR >= 3`) |
| `AEOUT` | `str` | No | `"RECOVERED/RESOLVED"`, `"RECOVERING/RESOLVING"`, `"NOT RECOVERED/NOT RESOLVED"`, or `"FATAL"` |

### 5.4 `LB` — Laboratory Results (`data/synthetic/lb.csv`)

> [!NOTE]
> `lb.csv` contains **strictly reported clinical input columns** — no `LBNRIND`, `LBUNITS_MIXED_FLAG`, or `PLANTED_ABNORMAL` columns exist in `lb.csv`. Alternate units (`10^3/µL`, `/µL`, `g/L`) scale `LBRESN`, `LBSTNRLO`, and `LBSTNRHI` consistently.

| Column | Type | Nulls Allowed | Description |
|---|---|---|---|
| `STUDYID` | `str` | No | Fixed `"RZ-SIM-001"` |
| `USUBJID` | `str` | No | Subject ID (FK → `DM`) |
| `LBSEQ` | `int` | No | Global sequential lab ID (`1–2400`) |
| `LBTEST` | `str` | No | `"PLATELETS"`, `"NEUTROPHILS"`, `"LYMPHOCYTES"`, `"HAEMOGLOBIN"`, `"CREATININE"` |
| `LBRESN` | `float` | No | Reported numeric value (in `LBUNIT`) |
| `LBUNIT` | `str` | No | Reported unit: `10^9/L`, `10^3/µL`, `/µL`, `g/dL`, `g/L`, `µmol/L` |
| `LBSTNRLO` | `float` | No | Lower limit of normal (in `LBUNIT`) |
| `LBSTNRHI` | `float` | No | Upper limit of normal (in `LBUNIT`) |
| `LBDTC` | `str` | No | Collection date (`YYYY-MM-DD`, or ~15% partial `YYYY-MM`) |

---

## 6. ML Interface Expectations

**Base API path (proposed):** `/api/v1/ai/cil-safety`  
All schemas below are implemented as **Pydantic v2 `BaseModel` classes** in `services/cil-safety/ml/ae_coding/interface.py` and `services/cil-safety/ml/lab/interface.py`.

### 6.1 Standard Response Envelope (`ServiceEnvelope` & `ServiceMeta`)

```json
{
  "success": true,
  "data": { "...": "AECodingResult or LabGradeResult dict" },
  "error": null,
  "meta": {
    "request_id": "req-fixture-001",
    "model_version": "CIL-ML-v0.1-PROPOSED",
    "latency_ms": 12.3
  }
}
```

Validation error response (`ValidationErrorDetail` / `LabValidationError`):

```json
{
  "success": false,
  "data": null,
  "error": {
    "field": "verbatim",
    "message": "verbatim must be a non-empty string",
    "code": "VERBATIM_EMPTY"
  },
  "meta": {
    "request_id": "req-err-001",
    "model_version": "CIL-ML-v0.1-PROPOSED",
    "latency_ms": 1.2
  }
}
```

### 6.2 AE Coding — `AECodingRequest` & `AECodingResult`

**Endpoint (proposed):** `POST /api/v1/ai/cil-safety/ae/code`

Request (`AECodingRequest`):
```json
{
  "verbatim": "low plts",
  "ae_seq": "AE003",
  "usubjid": "RZ-SIM-001-SITE01-0003",
  "study_id": "RZ-SIM-001"
}
```

| Field | Type | Required | Constraints |
|---|---|---|---|
| `verbatim` | `str` | ✅ | Non-blank; `1–1000` chars |
| `ae_seq` | `str` | ✅ | Non-blank |
| `usubjid` | `str` | ✅ | Non-blank |
| `study_id` | `str` | ✅ | Non-blank; defaults to `"RZ-SIM-001"` |

Response (`AECodingResult` — schema matches live `AECoder` output; real Day 3 predictions live in `ml-proposed-contracts/fixtures/ae_coding_real_predictions.json`):
```json
{
  "ae_seq": "AE003",
  "usubjid": "RZ-SIM-001-SITE01-0003",
  "verbatim": "low plts",
  "verbatim_normalized": "low plts",
  "top_candidates": [
    {
      "term_id": "CIL-AE-001",
      "preferred_term": "Thrombocytopenia",
      "soc": "Blood and Lymphatic System Disorders",
      "score": 0.68,
      "confidence": 0.62,
      "match_method": "tfidf"
    }
  ],
  "top_1_term_id": "CIL-AE-001",
  "top_1_confidence": 0.62,
  "review_status": "REVIEW_REQUIRED",
  "review_reason": "Confidence below threshold (0.62 < 0.80); abbreviation 'plts' requires clinical coder confirmation",
  "is_ambiguous": false,
  "model_version": "CIL-ML-v0.1-PROPOSED",
  "processed_at": "2026-11-25T09:00:02+00:00",
  "disclaimer": "PROPOSED INTERFACE ONLY — Not a trained model. Fixtures are synthetic examples for integration testing only."
}
```
*(For compound/ambiguous verbatims like `"N/V"`, `top_candidates` includes `CIL-GI-003`, `CIL-GI-001`, `CIL-GI-002`, `top_1_term_id` is `null`, `top_1_confidence` is `0.0`, `review_status` is `"AMBIGUOUS"`, and `is_ambiguous` is `true`. Full Day 3 validation metrics & threshold selection rationale are documented in `docs/day3_ae_validation_report.md`.)*

### 6.3 Lab Normalisation & Grading — `LabNormalisationRequest/Result` & `LabGradingRequest/Result`

**Endpoints (proposed):** `POST /api/v1/ai/cil-safety/lab/normalise` and `POST /api/v1/ai/cil-safety/lab/grade`

Normalisation schema (`LabNormalisationRequest` → `LabNormalisationResult`):
- Request: `analyte` (`AnalyteType`), `original_value` (`float >= 0`), `original_unit` (`str`), `original_lln` (`Optional[float > 0]`)
- Result: `analyte`, `original_value`, `original_unit`, `normalised_value` (`Optional[float]`), `normalised_unit` (`str`), `conversion_applied` (`bool`), `conversion_factor` (`Optional[float]`), `normalisation_note` (`str`), `unit_supported` (`bool`)

Grading request (`LabGradingRequest`):
```json
{
  "analyte": "PLATELETS",
  "original_value": 45000.0,
  "original_unit": "/µL",
  "lln": 150000.0
}
```
*(Optional fields: `lln_unit`, `usubjid`, `lb_seq`.)*

Grading response (`LabGradeResult`, `rule_version = "CIL-CTCAE-SPRINT-v0.3-DEMO"`):
```json
{
  "analyte": "PLATELETS",
  "original_value": 45000.0,
  "original_unit": "/µL",
  "original_lln": 150000.0,
  "value_norm": 45.0,
  "unit_norm": "10^9/L",
  "lln": 150.0,
  "grade": 3,
  "grade_label": "GRADE_3",
  "grading_status": "GRADED",
  "grade_rationale": "Normalised 45000.0 /µL -> 45.0 10^9/L (factor 0.001). 25.0 <= 45.0 < 50.0 10^9/L -> CTCAE Grade 3 Thrombocytopenia.",
  "contradictory_lln": false,
  "unit_supported": true,
  "pending_clarification": false,
  "requires_clinical_review": true,
  "rule_version": "CIL-CTCAE-SPRINT-v0.3-DEMO",
  "disclaimer": "CTCAE grading thresholds used are for demonstration only."
}
```
Special grade codes (`CTCAEGrade`): `0` (`NORMAL` provisional), `1–4` (`GRADE_1`–`GRADE_4`, with **Haemoglobin Grade 4 not graded in this sprint**), `-1` (`UNKNOWN` for unsupported unit or contradictory LLN), `-2` (`PENDING` with `pending_clarification=true` for `CREATININE`). Real Day 3 outputs and reconciliation adapter records live in `ml-proposed-contracts/fixtures/lab_grading_real_outputs.json` and `docs/day3_lab_grading_report.md`.

---

## 7. Example Fixture Locations

| Fixture | Contents | Status |
|---|---|---|
| `ml-proposed-contracts/fixtures/ae_coding_examples.json` | 5 illustrative examples (`AUTO_CODED` exact & British spelling, `REVIEW_REQUIRED` abbreviation, `AMBIGUOUS` `"N/V"`, `REVIEW_REQUIRED` unknown; uses `CIL-*` IDs) | PROPOSED (Unapproved, Pydantic-validated) |
| `ml-proposed-contracts/fixtures/lab_grading_examples.json` | 10 illustrative examples (Platelets Normal & G1–G4, mixed `/µL`, Haemoglobin `g/L`, Creatinine `PENDING` `-2`, unsupported unit `-1`, contradictory LLN `-1`) | PROPOSED (Unapproved, Pydantic-validated) |
| `data/fixtures/sample_*.csv` | 8-row samples of `dm`, `ex`, `ae`, `lb` | Reference data fixtures |

> [!NOTE]
> Fixtures in `ml-proposed-contracts/fixtures/` are **PROPOSED and NOT approved API contracts**. Tanmay owns the finalized HTTP API contracts in coordination with the lead developer before promoting anything into `contracts/`.

---

## 8. Dependencies

Verified project-local runtime is **Python 3.11.18** (installed via `uv python install 3.11`, `/Users/mehraabsingh/.local/share/uv/python/cpython-3.11.18-macos-aarch64-none/bin/python3.11`). System `python3` (`3.9.6`) is left unmodified.

```bash
cd "/Users/mehraabsingh/Desktop/CIL(TEAMB)"
uv python install 3.11
uv venv .venv --python 3.11 --seed
source .venv/bin/activate
pip install -r requirements.txt
```

**Core ML packages (verified in `requirements.txt` for Python 3.11.18):**

| Package | Pinned Version | Purpose |
|---|---|---|
| `pandas` | `2.3.3` | Synthetic data manipulation |
| `numpy` | `2.4.6` | Numerical operations, seeded RNG |
| `pydantic` | `2.14.4` (`pydantic_core==2.50.5`) | Request/response contract validation & settings |
| `RapidFuzz` | `3.14.6` | Fuzzy matching & evaluation near-duplicate checks |
| `scikit-learn` | `1.9.1` (`scipy==1.17.1`, `joblib==1.6.0`) | TF-IDF vectoriser + LogReg classifier (Day 3+) |
| `pytest` | `8.4.2` | Test runner |
| `pytest-cov` | `5.0.0` (`coverage==7.17.5`) | Coverage reporting |

*(Note: `requirements.txt` pins ML dependencies only; Tanmay independently manages service packages such as `fastapi`, `uvicorn`, `sqlalchemy`, etc., in service requirements or Docker images without conflict.)*

---

## 9. Test Command

`pyproject.toml` sets `testpaths = ["services/cil-safety/ml/tests"]` and `pythonpath = ["services/cil-safety"]`.

```bash
cd "/Users/mehraabsingh/Desktop/CIL(TEAMB)"
source .venv/bin/activate

# Run all ML tests
pytest services/cil-safety/ml/tests/ -v

# Run with coverage
pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing
```

**Verified Test Results (`.venv/bin/pytest`, Python 3.11.18):**
- Foundation suite (`feature/ml-foundation`): `18 passed, 0 failed, 0 skipped` (`0.64s`) via `pytest services/cil-safety/ml/tests/ -v`
- Full Day 1–2 suite (`feature/synthetic-clinical-data`):
  - `pytest services/cil-safety/ml/tests/ -v` → **33 passed, 0 failed, 0 skipped** (`0.89s`)
  - `pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing` → **33 passed** (`1.13s`), **97% total coverage** (`978` statements, `34` missed)
  - Breakdown: `test_clinical_data_generator.py` (`15` tests), `test_interfaces_and_evaluation.py` (`10` tests), `test_terminology_dictionary.py` (`8` tests).

---

## 10. Known Limitations

| Limitation | Impact on Service Integration | Workaround |
|---|---|---|
| AE coding engine (`coder.py`) not yet implemented | Cannot return live ML predictions yet | Use `ml-proposed-contracts/fixtures/ae_coding_examples.json` (illustrative only) for integration tests |
| Creatinine grading rules pending Q1 | Lab grading returns `CTCAEGrade.PENDING (-2)` | Handle `pending_clarification: true` cleanly in UI/API |
| Haemoglobin Grade 4 not graded in this sprint | Severe anaemia `< 8.0 g/dL` returns `GRADE_3` | Surface `grade_rationale` clinical-review note to safety team |
| Provisional thresholds (`0.80` / `0.60`) uncalibrated | Threshold values subject to Day 3 validation calibration | Read thresholds from `StudyConfig` (`ml/config/__init__.py`) rather than hardcoding |
| Original dictionary has `100` terms across `13` SOCs | Out-of-vocabulary verbatims route to `REVIEW_REQUIRED` | Build Review Queue & human override flow regardless |

---

## 11. Pending Decisions (NOT Approved Yet)

All open domain and contract questions in [`docs/clarifications.md`](clarifications.md) (Q1–Q10) and proposed ML schemas in `ml-proposed-contracts/` remain **PROVISIONAL AND UNAPPROVED** pending lead developer / coordinated service sign-off:
- **Q1:** Creatinine CTCAE cutoffs (fold-over-baseline vs. ULN) & canonical unit (`mg/dL` vs. `µmol/L`)
- **Q2–Q3:** Partial `YYYY-MM` date overlap & ongoing AE (`AEENDTC = ""`) lookforward cap (`90` days provisional)
- **Q4:** Single vs. dual AE record creation for compound verbatims (`N/V`)
- **Q5:** Global `0.80` threshold vs. per-SOC configurability
- **Q6–Q7:** Override payload & Review Queue API contract boundaries (Tanmay owns API contracts & reconciliation engine)
- **Q9–Q10:** `Standard of Care` `EXDOSE=null` / `EXDOSU="N/A"` confirmation & promotion from `ml-proposed-contracts/` to `contracts/`

---

## 12. Ownership Boundaries & Integration Instructions

### 12.1 Agreed Team B Ownership
- **Mehraab Singh (ML Owner):** Synthetic data generation (`ml/data_gen/`), original clinical terminology dictionary (`ml/terminology/`), text preprocessing (`ml/preprocessing/`), AE coding models (`ml/ae_coding/`, `ml/models/`), confidence scoring, laboratory unit conversion (`ml/lab/`), laboratory toxicity grading (`ml/lab/`), ML evaluation & model card (`ml/evaluation/`).
- **Tanmay (Service Owner):** FastAPI service, finalized API contracts, database persistence, **reconciliation engine**, patient timeline, summary endpoints, authentication & RBAC, audit infrastructure, review queue API, Docker and shared Docker Compose integration (`docker-compose.yml`).
- **Shared:** Integration tests and peer reviews.

### 12.2 Exact ML Python Import Paths & Interfaces

Ensure `services/cil-safety` is on `PYTHONPATH` (or add it at app startup / editable install):

```python
# Study Configuration
from ml.config import (
    STUDY_ID,
    DEFAULT_SEED,
    N_SUBJECTS,
    SUBJECTS_PER_ARM,
    SITES,
    INVESTIGATIONAL_ARM,
    CONTROL_ARM,
    AUTO_CODE_THRESHOLD,   # 0.80 — PROVISIONAL PENDING APPROVAL
    REVIEW_THRESHOLD,      # 0.60 — PROVISIONAL PENDING APPROVAL
    StudyConfig,
)

# Original Non-MedDRA Terminology Dictionary
from ml.terminology import (
    ClinicalTerm,
    TermDictionary,
    TERM_DICTIONARY,
    validate_dictionary,
)

# Preprocessing
from ml.preprocessing import normalize_verbatim

# Proposed AE Coding Interface (NOT finalized API contract)
from ml.ae_coding.interface import (
    ReviewStatus,
    TermCandidate,
    AECodingRequest,
    AECodingResult,
    AECodingResponse,
    ServiceMeta,
    ServiceEnvelope,
    ValidationErrorDetail,
    validate_request,
)

# Laboratory Normalisation & CTCAE Grading Engine (Day 3 Implemented)
from ml.lab import (
    AnalyteType,
    CTCAEGrade,
    GradingStatus,
    ANALYTE_AE_MAPPING,
    LAB_RULE_VERSION,
    UNIT_CONVERSION_FACTORS,
    CANONICAL_UNITS,
    LabNormalisationRequest,
    LabNormalisationResult,
    LabGradingRequest,
    LabGradeResult,
    LabReconciliationRecord,
    LabValidationError,
    normalise_lab,
    grade_lab,
    grade_labs_batch,
    grade_lb_dataframe,
    prepare_lab_reconciliation_outputs,
    validate_lab_request,
)

# Evaluation & Reconciliation Evaluation Criteria (Day 3 evaluation over Tanmay's engine)
from ml.evaluation.plan import (
    SplitType,
    AnnotationRecord,
    ReconciliationEvalCriteria,
    detect_near_duplicates,
    validate_split_integrity,
    check_locked_test_readiness,
)
```

### Step 2: Validate incoming HTTP requests
```python
errors = validate_request(payload_dict_or_model)
if errors:
    # Return HTTP 422 with {"success": False, "data": None, "error": errors[0].model_dump(), "meta": ...}
    ...
```

### Step 3: Call the trained ML AE coder (`AECoder` — Day 3 Implemented)
```python
from ml.ae_coding.coder import AECoder, get_default_ae_coder

coder = get_default_ae_coder()  # Safely loads SHA-256-verified JSON+NPZ model (no pickle)
result: AECodingResult = coder.code(request)
```

### Step 4: Wrap in `ServiceEnvelope`, persist, and route to Review Queue
```python
import time
import uuid

request_id = str(uuid.uuid4())
t0 = time.monotonic()
result = coder.code(request)
latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

envelope: dict = AECodingResult.wrap_in_envelope(result, request_id, latency_ms)

# Service owns persistence & review queue routing:
# await db.save_ae_coding_result(result, request_id, current_user)
# if result.review_status in (ReviewStatus.REVIEW_REQUIRED, ReviewStatus.AMBIGUOUS, ReviewStatus.CONFLICT):
#     await review_queue.enqueue(result, request_id)
```

### Step 5: Audit logging (GxP traceability)
Tanmay's service must persist an immutable audit record per coding/override event:
```
utc_timestamp | request_id | user_id | action (AUTO_CODED/HUMAN_OVERRIDE) | usubjid | ae_seq | verbatim | top_1_term_id | final_term_id | top_1_confidence | review_status | model_version | override_reason
```

---

## 13. What Tanmay Owns & Can Start Immediately

- **FastAPI service skeleton & API contracts** — finalized routers and OpenAPI schemas under `/api/v1/ai/cil-safety`
- **DB schema & migrations** — using §5 `DM`/`EX`/`AE`/`LB` schemas + `ae_coding_results`, `lab_grades`, `reconciliation_gaps`, `review_queue`, `audit_log` tables
- **Auth & RBAC middleware** — roles for CDM, Safety Review Team, Medical Monitor
- **Reconciliation engine** — matching abnormal lab records against `AE` records within temporal windows (handling `YYYY-MM` partial dates and ongoing AEs per Q2–Q3); evaluated later against **all eligible severe labs** in `lb.csv` (`ReconciliationEvalCriteria`)
- **Patient timeline & summary endpoints** — subject-level chronological views and study/arm/SOC safety aggregations
- **Review queue & override workflow** — handling `REVIEW_REQUIRED`, `AMBIGUOUS`, `CONFLICT`, reconciliation gaps, and human overrides
- **Audit infrastructure** — immutable GxP log table & UTC timestamping
- **Docker & Docker Compose integration** — full service Dockerfiles and shared `docker-compose.yml` (the current root `docker-compose.yml` is a non-blocking provisional stub)
- **Request validation & contract tests** — calling `validate_request()`, `validate_lab_request()`, `AECodingResult.wrap_in_envelope()`, and mocking ML calls with `ml-proposed-contracts/fixtures/`

---

## 14. What Requires Mehraab's Day 3 ML Completion

- Trained AE coding engine (`AECoder`: RapidFuzz baseline + TF-IDF + Logistic Regression) and calibrated confidence scoring
- Confidence threshold empirical calibration on verified `VALIDATION` split (`annotation_template.csv` + `plan.py`)
- Deterministic laboratory unit conversion & CTCAE toxicity grading runtime (`ml/lab/`) supplying outputs to Tanmay's reconciliation engine
- ML evaluation report & model card (`ml/evaluation/`), plus Day 3 ML tests (`test_ae_coding.py`, `test_lab_grading.py`, `test_evaluation.py`) and joint Mehraab + Tanmay annotation/integration tests

---

## 15. Service Integration Pattern

The ML layer is imported directly as a local Python package (no internal HTTP hop):

```python
from ml.ae_coding import AECoder, AECodingRequest, AECodingResult, validate_request

coder = AECoder()  # Day 4 default loads CIL-AE-HYBRID-v0.4-DEMO (threshold=0.90) from ae_hybrid_v04/
                 # (Use backend="tfidf_logreg" for legacy v0.3 or backend="rapidfuzz" for lexical baseline)
req = AECodingRequest(**body_dict)
result = coder.code(req)
response_payload = AECodingResult.wrap_in_envelope(
    result=result,
    request_id=request_id,
    latency_ms=latency_ms,
)
```

---

## 16. Day 3 AE Coding & Validation Handoff (2026-11-26)

| Component | Module / Path | Summary |
|---|---|---|
| **Clinical Preprocessing** | `ml.preprocessing.preprocess_verbatim` | Unicode NFKC, whole-word clinical abbreviations (`plts`, `hb`, `anc`), UK/US spelling unification, grade tag extraction, negation/uncertainty preservation, ambiguity/multi-event detection |
| **RapidFuzz Baseline** | `ml.ae_coding.RapidFuzzAECoder` | Distinct top-3 lexical scoring (`56.19%` Top-1, `74.25%` Top-3 on unseen dev validation; raw scores explicitly marked non-probabilistic) |
| **Trained AE Classifier** | `ml.ae_coding.TfidfLogRegAECoder` | Character n-gram `(3, 5)` TF-IDF + balanced Logistic Regression (`C=8.0`, grouped OOF `T=0.650006`); **`70.90%` Top-1**, **`83.28%` Top-3**, **`71.42%` Macro F1**, **`97.50%` auto-coded accuracy** at threshold **`0.95`**, **`20/20` safety pass** |
| **Safe Model Artifact** | `services/cil-safety/ml/models/artifacts/ae_tfidf_logreg/` | Pickle-free `weights.npz` (`1.63 MB`) + `metadata.json` (`144 KB`) + `manifest.sha256.json` |
| **Training Command** | `services/cil-safety/ml/ae_coding/train.py` | `PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/ae_coding/train.py --seed 42 --report-json docs/day3_ae_validation_report.json` |
| **Real Predictions Fixture** | `ml-proposed-contracts/fixtures/ae_coding_real_predictions.json` | Live trained model outputs separate from Day 2 illustrative fixture |
| **Service Backend Status** | *(Owned by Tanmay)* | No FastAPI service/backend files exist yet on remote branches; ML layer is operational standalone, while HTTP endpoint checkpoint awaits Tanmay's integration |

---

## 17. Day 4 Optimization, Evaluation & Reconciliation Readiness Handoff (2026-11-27)

| Component | Module / Path | Summary |
|---|---|---|
| **Day 4 Champion AE Coder** | `ml.ae_coding.HybridRerankerAECoder` (`CIL-AE-HYBRID-v0.4-DEMO`) | Multi-expert simplex ensemble (`char_wb`, `char_raw`, `word+char union`, generative `MultinomialNB`, TF-IDF centroids, dense `TruncatedSVD(180)`, `RapidFuzz`) + top-15 consensus reranking (`threshold=0.90`); **secondary filtered-disjoint development split `DEV_HOLDOUT_V2` (`n=200`, excluded from `TRAIN` filtering — not independent): `70.00%` Top-1, `83.00%` Top-3, `67.67%` Macro F1, `97.83%` auto-coded precision, `ECE=0.0682`**; **`36/36` safety pass** |
| **Day 4 Frozen Model Artifact** | `services/cil-safety/ml/models/artifacts/ae_hybrid_v04/` | SHA-256-verified JSON + compressed `.npz` (`12.1 MB` weights, `allow_pickle=False`); default loaded automatically by `AECoder()` |
| **Reconciliation Evaluation Suite** | `ml.evaluation.reconciliation_eval` & `ml-proposed-contracts/fixtures/reconciliation_scenarios.json` | Independent benchmark covering all `45` severe G3+ `lb.csv` records (`15` gaps + `30` matched, excluding `480` `PENDING` Creatinine rows) and `9` explicit edge-case scenarios |
| **Locked Human Test Workflow** | `ml.evaluation.run_locked_test_eval` | Blinded annotation workbook generator + Cohen's kappa + strict `TEST_LOCKED` readiness gate (`status=PENDING_HUMAN_ANNOTATIONS`, exit code `2` while `0` human annotations exist) |
| **Evaluation Report & Model Card** | `docs/evaluation-report.md` & `docs/model-card.md` | Complete candidate A–E comparison, calibration/ECE analysis, SOC breakdown, safety gate results, lab/reconciliation audit, and governance card |
| **Service Integration Adapter** | `ml.integration.CILSafetyMLService` & `ml.integration.create_ml_preview_wsgi_app` | Zero-HTTP drop-in `ServiceEnvelope` handlers (`handle_ae_code`, `handle_ae_batch`, `handle_lab_normalise`, `handle_lab_grade`, `handle_lab_reconciliation_prepare`, `health_check`) plus stdlib WSGI local preview server (FastAPI auth/RBAC/DB/Docker remain Tanmay's pending scope) |

*End of Handoff Document — Updated Day 4 (2026-11-27)*

---

## 18. Service Layer Handoff — Tanmay (Service Owner), 2026-11-28

**Owner / branch:** Tanmay Kataria · `feature/cil-service` · base `13fe253` (main after PR #9)

**Timeline note (honest status):** Service work started on Sat 28 Nov, after the Wed 25 Nov
contract freeze and the Thu/Fri checkpoints had passed. Everything below was written and
verified on 28 Nov; nothing is backdated. Recovery plan: get this branch reviewed by Mehraab
and merged before Mon 30 Nov 11:00 code freeze; get written lead approval for the proposed
contract items listed in `contracts/cil-safety/README.md`.

| Area | Path | Status |
|---|---|---|
| FastAPI app, envelope, X-Request-ID, JSON logs | `services/cil-safety/app/` | Done |
| All 5 business endpoints + health | `app/api/routes_core.py`, `routes_clinical.py` | Done |
| Review queue + physician confirm/override (proposed paths) | `app/api/routes_review.py`, `app/review/` | Done |
| Reconciliation engine (±7 d, partial dates, ongoing AEs) | `app/reconciliation/` | Done |
| JWT + RBAC (draft matrix) | `app/security/` | Done |
| Append-only audit (DB triggers) | `app/audit/`, `app/database/schema.py` | Done |
| SQLite persistence + CSV loader | `app/database/` | Done |
| Contracts: OpenAPI, JSON schemas, real fixtures, permission matrix | `contracts/cil-safety/` | Proposed, needs approval |
| Dockerfile + root Compose | `services/cil-safety/Dockerfile`, `docker-compose.yml` | Done |
| Runbook / design notes | `services/cil-safety/README.md`, `docs/service-notes.md` | Done |

**Interface used from ML (unchanged):** `ml.integration.CILSafetyMLService` (`handle_ae_batch`,
`handle_lab_grade`, `health_check`), `ml.lab.prepare_lab_reconciliation_outputs`,
`ml.terminology.TERM_DICTIONARY`. No files under `services/cil-safety/ml/` were modified.
Shared files touched: `pyproject.toml` (added `services/cil-safety/tests` to `testpaths`),
`.gitignore` (track `.env.example`, ignore `services/cil-safety/var/`), `docker-compose.yml`.

**Commands run / actual results (Python 3.11.18, macOS arm64):**
- `pytest services/cil-safety/tests -q` → 124 passed. Full repo `pytest -q` (ML + service) → 224 passed, 0 failed.
- `docker compose up --build cil-safety` → container healthy; `scripts/demo.sh` ran end to end against it; container logs contained no subject IDs or verbatims.
- Reconciliation vs planted gaps (seed 42, Mehraab's scorer, strict mode): precision 1.000,
  recall 1.000 (15 TP / 0 FP / 0 FN / 30 TN). Shared scenarios: 9/9.

**Pending decisions:** review/audit paths; `/health` auth; proposed matrix entries; SQLite;
creatinine handling (Q1); Compose ports/service names with Teams A/C.

**Next task / owner:** Mehraab reviews `feature/cil-service` (Tanmay); both rehearse the demo
with `services/cil-safety/scripts/demo.sh` (shared); Tanmay requests lead approval of contract items.

---

## 19. Service Layer — Final Gap Closure, Tanmay (Service Owner), 2026-11-30

**Owner / branch:** Tanmay Kataria · `feature/cil-service-final` · base `bac1192` (main after PR #10)

Gap analysis against the official Team B brief (`RayzeBio_AI-ML_Sprint_Team_B_CIL.pdf`) after PR #10, and what this branch closes:

| Brief requirement | Gap found | Fix |
|---|---|---|
| Demo "through the API (Swagger UI is fine)" with a forbidden role | Swagger had no Authorize button (auth header read manually) | `HTTPBearer` scheme `BearerJWT` declared on all protected routes; health stays public |
| Audit "any action that creates or changes a record" | Reconciliation statuses changed by a decision were not audited | `RECONCILIATION_STATUS_CHANGED` entry per changed lab (old → new status, actor, reason) |
| Reconciliation "precision and recall reported against planted gaps" | Numbers only in service notes; eval report said backend "pending" | `scripts/evaluate_reconciliation.py` + `docs/reconciliation-evaluation.json`; `docs/evaluation-report.md` §9 with real failure examples |
| "At least one end-to-end test on a fixture" | Tracked-fixture fallback path untested | `tests/test_fixture_e2e.py` (service runs on `data/fixtures/` only) |
| Deliverable `README.md`: purpose, run, test, examples | No root README | `README.md` with results table and limitations |
| Generator/seed "reproducible", "starts with one command" | Local run needed several manual steps | `scripts/seed.py` (`--reset`, `--skip-generate`) via a shared `app/database/bootstrap.py` |

Contract bumped to **0.1.1** (non-breaking: security scheme declaration + new audit action; changelog in `contracts/cil-safety/README.md`).

**Commands run / actual results (30 Nov, Python 3.11.18):**
- `pytest services/cil-safety/tests -q` → 128 passed; full repo `pytest -q` → 228 passed, 0 failed.
- `scripts/evaluate_reconciliation.py --seed 42` → strict precision 1.000 / recall 1.000 (15/0/0/30); flagged-for-review precision 0.833 / recall 1.000; scenarios 9/9.
- `scripts/seed.py --reset` → DM 120, EX 421, AE 611, LB 2400; 15 gaps, 27 matched, 3 pending AE confirmation, 480 creatinine excluded.
- `docker compose up --build cil-safety` → healthy, OpenAPI v0.1.1 with `BearerJWT`; `scripts/demo.sh` exit 0 (only the intended 403/401 steps error); 0 subject IDs in container logs.

**Not in Service Owner scope (reported, not changed):** AE top-1/top-3 on 300 hand-labelled verbatims is still unmeasured (`TEST_LOCKED` = 0 rows); development holdout is 70.0% / 83.0%, below the 0.85 / 0.95 targets.

**Next / owner:** Mehraab reviews and merges before 11:00 IST code freeze (Tanmay to request); both rehearse `scripts/demo.sh` after `scripts/seed.py --reset`.
