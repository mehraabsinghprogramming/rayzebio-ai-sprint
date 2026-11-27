# CIL Safety ML — Setup & Developer Guide

> **ML Owner:** Mehraab Singh  
> **Sprint:** RayzeBio CIL ML Sprint — Day 1 to Day 3  
> **Status:** Day 3 ML engines implemented (clinical preprocessing, RapidFuzz baseline, TF-IDF + LogReg AE coder, deterministic lab normaliser & CTCAE grader); Day 4 locked-test evaluation & service endpoint integration pending

---

## Python Environment & Compatibility

| Target / Environment | Version / Location | Notes |
|---|---|---|
| Sprint requirement | **Python 3.11** | Verified runtime is **Python 3.11.18** inside project-local `.venv`. |
| Local `.venv` interpreter | **Python 3.11.18** | Installed via `uv python install 3.11` (`/Users/mehraabsingh/.local/share/uv/python/cpython-3.11.18-macos-aarch64-none/bin/python3.11`). |
| System `python3` | Python 3.9.6 | Do not use system `python3` or modify it globally; always activate `.venv` or invoke `.venv/bin/python`. |

---

## Quick Start (macOS)

```bash
# 1. Navigate to the repository root
cd "/Users/mehraabsingh/Desktop/CIL(TEAMB)"

# 2. Ensure Python 3.11 is installed (via uv) and create a project-local .venv
uv python install 3.11
uv venv .venv --python 3.11 --seed

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Install exact pinned ML dependencies
pip install -r requirements.txt

# 5. Regenerate synthetic clinical datasets locally (deterministic seed=42)
python services/cil-safety/ml/data_gen/run_generator.py --seed 42 --output-dir data/synthetic

# 6. Train and validate the AE coding model deterministically (seed=42)
PYTHONPATH=services/cil-safety python services/cil-safety/ml/ae_coding/train.py --seed 42 --report-json docs/day3_ae_validation_report.json

# 7. Run tests from repository root
pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing
```

---

## Directory Layout

```
.
├── contracts/                  # Shared, finalized API contracts — do NOT modify without lead dev approval
├── data/
│   ├── README.md               # Data tracking & regeneration policy
│   ├── fixtures/               # Small reference fixtures — TRACKED in git
│   ├── ground_truth/           # Protected ground-truth metadata — GITIGNORED, regenerate locally
│   └── synthetic/              # Generated SDTM-style CSVs — GITIGNORED, regenerate locally
├── docs/
│   ├── clarifications.md       # Technical clarification questions for lead developer
│   ├── design_note.md          # Initial ML design note
│   └── handoff.md              # Service integration handoff document
├── ml-proposed-contracts/      # PROPOSED ML interface fixtures — NOT finalized API contracts
│   └── fixtures/
│       ├── ae_coding_examples.json
│       └── lab_grading_examples.json
├── services/
│   └── cil-safety/
│       ├── README_ML.md        # This file
│       └── ml/
│           ├── __init__.py
│           ├── config/         # Study constants & Pydantic v2 StudyConfig
│           ├── terminology/    # Original non-MedDRA demonstration dictionary (dictionary.py, dictionary_data.json)
│           ├── data_gen/       # Seeded synthetic SDTM-style data generator (DM, EX, AE, LB)
│           ├── preprocessing/  # AE verbatim normalisation utilities
│           ├── ae_coding/      # Proposed AE coding request/result schemas (Day 3 engine TBD)
│           ├── models/         # ML model wrappers placeholder (Day 3)
│           ├── lab/            # CTCAE lab unit conversion & toxicity grading schemas (Day 3 engine TBD)
│           ├── evaluation/     # Split policy, leakage prevention, & annotation template
│           └── tests/          # pytest suite & shared conftest.py fixtures
│               ├── conftest.py
│               ├── test_clinical_data_generator.py
│               ├── test_terminology_dictionary.py
│               └── test_interfaces_and_evaluation.py
├── docker-compose.yml          # Provisional stub (Docker/Compose owned by Tanmay)
├── pyproject.toml              # Project metadata & pytest configuration (`requires-python = ">=3.11,<3.12"`)
└── requirements.txt            # Pinned Python 3.11.18 ML dependencies (service deps owned separately by Tanmay)
```

---

## Generating Synthetic Data

The generator (`services/cil-safety/ml/data_gen/generator.py` and `run_generator.py`) produces deterministic, 100% fictional SDTM-style synthetic datasets for study `RZ-SIM-001` (`seed=42`):

- `dm.csv` — Demographics (`120` subjects across `SITE01`–`SITE04`: `60` `Ac-225 Investigational`, `60` `Standard of Care`)
- `ex.csv` — Exposure records
- `ae.csv` — Adverse Events with varied verbatim quality issues (`N/V`, casing, spelling variants, abbreviations)
- `lb.csv` — Laboratory results covering the **5 required analytes**:
  1. **Platelets** (`10^9/L`)
  2. **Neutrophils** (`10^9/L`)
  3. **Lymphocytes** (`10^9/L`)
  4. **Haemoglobin** (`g/dL`)
  5. **Creatinine** (CTCAE grading pending clarification — see `docs/clarifications.md`)

Generated CSVs land in `data/synthetic/` and ground-truth metadata lands in `data/ground_truth/ground_truth_metadata.json`. Both outputs are gitignored and must be regenerated locally; never pass `data/ground_truth/` as model input.

---

## Running Tests

```bash
cd "/Users/mehraabsingh/Desktop/CIL(TEAMB)"
source .venv/bin/activate
pytest services/cil-safety/ml/tests/ -v
pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing
```

`services/cil-safety/ml/tests/conftest.py` adds `services/cil-safety` to `sys.path` automatically and provides `repo_root`, `cil_safety_dir`, `synthetic_data_dir`, and `study_config` fixtures.

### Latest Day 4 Verification (`feature/ae-model-optimization` + `feature/ml-final-evaluation` + `feature/ml-service-integration`)

- **Command:** `.venv/bin/python -m pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing`
- **Runtime:** Python `3.11.18` (`.venv`), `pytest 8.4.2`, offline execution verified
- **Automated Test Suite:** `100 passed, 0 failed, 0 skipped` (`91%` statement coverage across `3,465` ML lines)
- **AE Coding Champion (`CIL-AE-HYBRID-v0.4-DEMO`):**
  - `DEV_BENCHMARK_V1` (`n=299`): `71.24%` Top-1, `85.95%` Top-3, `70.69%` Macro F1, `33.44%` auto-coding coverage at `98.00%` precision (`threshold=0.90`), `ECE=0.0498`, `36/36` safety cases passed (`0` false auto-codes).
  - Secondary filtered-disjoint development split `DEV_HOLDOUT_V2` (`n=200`, excluded from `TRAIN` filtering — not independent): `70.00%` Top-1 (`+4.50 pp` vs Day 3 `v0.3`, `+16.00 pp` vs `RapidFuzz`), `83.00%` Top-3, `67.67%` Macro F1, `23.00%` coverage at `97.83%` precision (`1` error), `ECE=0.0682`, `36/36` safety cases passed.
  - Preserved legacy Day 3 model (`CIL-AE-TFIDF-LR-v0.3-DEMO`) in `ml/models/artifacts/ae_tfidf_logreg/`.
- **Lab Grading & Reconciliation Readiness:** `56` hand-built boundary/unit cases pass `100%`; Creatinine returns `CTCAEGrade.PENDING (-2)`; full `lb.csv` (`2,400` rows -> `45` severe G3+ / `15` gaps / `30` matched / `480` PENDING) and all `9` scenarios in `ml-proposed-contracts/fixtures/reconciliation_scenarios.json` verified via `reconciliation_eval.py`.
- **`TEST_LOCKED` Safeguard:** Empty (`0` human annotations) and explicitly blocked (`PENDING_HUMAN_ANNOTATIONS`, exit code `2`) in `ml/evaluation/run_locked_test_eval.py` until `>= 300` hand-labelled non-AI records are collected. See [evaluation-report.md](../../docs/evaluation-report.md) and [model-card.md](../../docs/model-card.md).

---

## Current Implementation Status

| Component | Status | Notes |
|-----------|--------|-------|
| Repository layout & `.gitignore` | ✅ Done | Flattened at repo root; synthetic/ground-truth outputs ignored |
| `.venv` (Python 3.11.18) & `requirements.txt` | ✅ Done | Pinned scientific & testing stack (Tanmay manages service dependencies independently) |
| `ml/config/__init__.py` | ✅ Done | Pydantic v2 `StudyConfig` & `RZ-SIM-001` constants |
| `ml/tests/conftest.py` | ✅ Done | Shared `sys.path` & pytest fixtures |
| `ml/data_gen/` | ✅ Done | Seeded `DM`, `EX`, `AE`, `LB` generator + CLI runner |
| `ml/terminology/` | ✅ Done | Original non-MedDRA demonstration dictionary (`100` terms, `13` SOCs) |
| `ml/preprocessing/` | ✅ Done | Unicode/abbrev/UK-US normalisation + Day 4 negation/double-negation/historical/injection guards |
| `ml/ae_coding/` & `ml/models/` | ✅ Done | Champion `CIL-AE-HYBRID-v0.4-DEMO` (`ae_hybrid_v04/`), Day 3 `v0.3`, RapidFuzz, SHA-256 JSON+NPZ |
| `ml/lab/` (`feature/lab-grading`) | ✅ Done | Deterministic lab unit converter & CTCAE grading engine; `56` boundary cases + Creatinine `PENDING` |
| `ml/evaluation/` | ✅ Done | `DEV_BENCHMARK_V1` (`299`), filtered-disjoint `DEV_HOLDOUT_V2` (`200`), `reconciliation_eval.py`, blinded `run_locked_test_eval.py` |
| `ml/integration/` & local WSGI preview | ✅ Done (ML Adapter) | `CILSafetyMLService` (`ServiceEnvelope` handlers) + stdlib `wsgi_preview.py`; FastAPI/DB/RBAC/reconciliation engine/Docker await Tanmay |

---

## Key Configuration

See `services/cil-safety/ml/config/__init__.py`:

| Setting / Constant | Value |
|--------------------|-------|
| `STUDY_ID` | `RZ-SIM-001` |
| `DEFAULT_SEED` | `42` |
| `N_SUBJECTS` | `120` |
| `SUBJECTS_PER_ARM` | `60` |
| `SITES` | `SITE01` (UK), `SITE02` (USA), `SITE03` (Germany), `SITE04` (Australia) |
| `INVESTIGATIONAL_ARM` | `Ac-225 Investigational` |
| `CONTROL_ARM` | `Standard of Care` |
| `AUTO_CODE_THRESHOLD` | `0.80` (**PROVISIONAL — PENDING APPROVAL**) |
| `REVIEW_THRESHOLD` | `0.60` (**PROVISIONAL — PENDING APPROVAL**) |

---

## Notes

- **Private company repository** — push only to authorised company private remote (`mehraabsinghprogramming/rayzebio-ai-sprint`); never make public.
- **No MedDRA license** — `ml/terminology/` is an original non-MedDRA demonstration dictionary for sprint testing only.
- **Proposed contracts only** — fixtures in `ml-proposed-contracts/fixtures/` are not finalized API contracts.
