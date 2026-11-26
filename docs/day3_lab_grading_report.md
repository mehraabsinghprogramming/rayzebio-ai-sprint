# Day 3 Laboratory Normalisation, CTCAE Grading & Reconciliation Compatibility Report

**Project:** RayzeBio CIL-Safety (`RZ-SIM-001`)  
**Owner:** Mehraab Singh (Team Lead & ML Owner)  
**Date:** 2026-11-26  
**Branch:** `feature/lab-grading`  
**Rule Version:** `CIL-CTCAE-SPRINT-v0.3-DEMO`

> [!IMPORTANT]
> **Regulatory & Clinical Scope Notice:**  
> This module applies the simplified deterministic CTCAE toxicity cutoffs specified for the `RZ-SIM-001` sprint demonstration. It is **not** a clinically validated medical device and does **not** claim full NCI CTCAE v5.0 compliance beyond those sprint rules. Creatinine grading thresholds remain `PENDING` clarification (`docs/clarifications.md` Q1).

---

## 1. Supported Analytes & Canonical Unit Normalisation

Implemented in [`services/cil-safety/ml/lab/normalizer.py`](../services/cil-safety/ml/lab/normalizer.py) using exact `decimal.Decimal` arithmetic across both laboratory measurements (`LBRESN`) and lower reference limits (`LBSTNRLO` / `lln`, plus optional `LBSTNRHI` / `uln`):

| Analyte (`AnalyteType`) | Canonical Unit | Supported Alternate Units & Factors | Precision / Case Safeguards |
| :--- | :--- | :--- | :--- |
| `PLATELETS` | `10^9/L` | `10^9/L`, `10^9/l`, `x10^9/L`, `×10⁹/L`, `G/L`, `10^3/µL`, `10^3/uL`, `10³/μL`, `K/µL`, `K/uL` (`× 1`); `/µL`, `/μL`, `/uL`, `cells/µL`, `/mm3`, `/mm³` (`× 0.001`) | Rejects mass unit `g/L` (lowercase) & `mg/dL` |
| `NEUTROPHILS` | `10^9/L` | Same explicit cell-count variants above (`× 1` and `× 0.001`) | Rejects `g/dL`, `g/L`, `µmol/L` |
| `LYMPHOCYTES` | `10^9/L` | Same explicit cell-count variants above (`× 1` and `× 0.001`) | Rejects `g/dL`, `g/L`, `µmol/L` |
| `HAEMOGLOBIN` | `g/dL` | `g/dL`, `g/dl`, `gm/dL`, `g/100mL` (`× 1`); `g/L`, `g/l`, `gm/L` (`× 0.1`) | Rejects `/µL`, `10^9/L`, `mmol/L`, `mg/dL` |
| `CREATININE` | `PENDING` | Recognises `µmol/L`, `μmol/L`, `umol/L`, `mg/dL` (no invented conversion factor) | Rejects incompatible units (`g/L`, `10^9/L`); returns `PENDING` |

All non-finite (`NaN`, `±Inf`), negative (`< 0`), boolean (`bool`), or blank-unit inputs are rejected cleanly. Unsupported or analyte-incompatible units return `unit_supported=False` and `CTCAEGrade.UNKNOWN` (`-1`) without silent guessing.

---

## 2. Deterministic CTCAE Toxicity Rules (`grader.py`)

Implemented in [`services/cil-safety/ml/lab/grader.py`](../services/cil-safety/ml/lab/grader.py) using deterministic rule boundaries (zero ML inference):

| Analyte | Normal (`0`, provisional) | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Missing/Bad LLN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PLATELETS` (`10^9/L`) | `>= LLN` | `< LLN and >= 75` | `< 75 and >= 50` | `< 50 and >= 25` | `< 25` | `UNKNOWN (-1)` |
| `NEUTROPHILS` (`10^9/L`) | `>= LLN` | `< LLN and >= 1.5` | `< 1.5 and >= 1.0` | `< 1.0 and >= 0.5` | `< 0.5` | `UNKNOWN (-1)` |
| `LYMPHOCYTES` (`10^9/L`) | `>= LLN` | `< LLN and >= 0.8` | `< 0.8 and >= 0.5` | `< 0.5 and >= 0.2` | `< 0.2` | `UNKNOWN (-1)` |
| `HAEMOGLOBIN` (`g/dL`) | `>= LLN` | `< LLN and >= 10.0` | `< 10.0 and >= 8.0` | `< 8.0` | **Not graded in sprint** (stays `GRADE_3` + review flag) | `UNKNOWN (-1)` |
| `CREATININE` | `PENDING (-2)` | `PENDING (-2)` | `PENDING (-2)` | `PENDING (-2)` | `PENDING (-2)` | `PENDING` (or `UNKNOWN` if incompatible unit / `ULN <= LLN`) |

### Creatinine Limitation
Per `docs/clarifications.md` Q1, creatinine cutoffs (fold-over-baseline vs. ULN multiple) and canonical units (`mg/dL` vs. `µmol/L`) remain unresolved by clinical/lead-developer governance. All validly reported creatinine records return `grade=CTCAEGrade.PENDING (-2)`, `pending_clarification=True`, `grading_status="PENDING_CLARIFICATION"`, and `eligible_for_reconciliation=False`.

---

## 3. Verification Results (Independent Boundaries & Synthetic `lb.csv`)

Test suite: [`services/cil-safety/ml/tests/test_lab_grading.py`](../services/cil-safety/ml/tests/test_lab_grading.py)  
Command:
```bash
.venv/bin/python -m pytest services/cil-safety/ml/tests/test_lab_grading.py -v --cov=services/cil-safety/ml/lab --cov-report=term-missing
```

- **Hand-built boundary & conversion table:** **55** explicit test cases with independently calculated expectations covering exact cutoffs, immediately below/above threshold values, `== LLN`, mixed `/µL` / `10^3/µL` / `g/L` / Unicode units, and Haemoglobin `< 8.0` Grade 4 exclusion → **55/55 passed (100%)**.
- **Automated unit & integration tests:** **22/22 test items passed** (`ml/lab/` line coverage `>90%`).
- **Real engine fixture outputs:** Generated separately in [`ml-proposed-contracts/fixtures/lab_grading_real_outputs.json`](../ml-proposed-contracts/fixtures/lab_grading_real_outputs.json) (without modifying the Day 2 illustrative fixture `lab_grading_examples.json`).
- **Full synthetic `data/synthetic/lb.csv` run (2,400 rows):**
  - `45` eligible Grade ≥ 3 severe lab events (`20` Platelets `GRADE_4`, `15` Neutrophils `GRADE_4`, `10` Haemoglobin `GRADE_3`)
  - `5` Grade 2 abnormalities (`3` Lymphocytes, `2` Neutrophils)
  - `480` Creatinine records cleanly marked `PENDING_CLARIFICATION` (`is_unresolved=True`)
  - `362` partial `YYYY-MM` collection dates preserved verbatim (`IS_PARTIAL_DATE=True`)

---

## 4. Python Integration & Reconciliation Outputs for Tanmay

Reconciliation rule remains **CTCAE Grade ≥ 3 without a matching AE within ±7 days** (owned by Tanmay).

```python
import pandas as pd
from ml.lab import (
    ANALYTE_AE_MAPPING,
    LabGradingRequest,
    grade_lab,
    grade_labs_batch,
    grade_lb_dataframe,
    prepare_lab_reconciliation_outputs,
)

# 1. Single record
res = grade_lab(
    LabGradingRequest(
        analyte="PLATELETS",
        original_value=45000.0,
        original_unit="/µL",
        lln=150000.0,
    )
)
# res.grade == CTCAEGrade.GRADE_3, res.value_norm == 45.0, res.grading_status == GradingStatus.GRADED

# 2. Batch reconciliation-ready outputs preserving partial LBDTC verbatim
lb_df = pd.read_csv("data/synthetic/lb.csv", keep_default_na=False)
reconciliation_records = prepare_lab_reconciliation_outputs(lb_df, min_grade=3)
# Each LabReconciliationRecord includes:
# lb_seq, usubjid, analyte, lbdtc (verbatim), is_partial_date, value_norm, unit_norm,
# lln_norm, grade, grade_label, grading_status, matching_term_id, matching_preferred_term,
# eligible_for_reconciliation, is_unresolved, unresolved_reason, rule_version
```

### Documented Severe Lab → AE Term Mapping (`ANALYTE_AE_MAPPING`)

| Analyte | Target Dictionary ID | Target Preferred Term | Status |
| :--- | :--- | :--- | :--- |
| `PLATELETS` | `CIL-AE-001` | `Thrombocytopenia` | Active |
| `NEUTROPHILS` | `CIL-AE-002` | `Neutropenia` | Active |
| `LYMPHOCYTES` | `CIL-AE-003` | `Lymphopenia` | Active |
| `HAEMOGLOBIN` | `CIL-AE-004` | `Anaemia` | Active |
| `CREATININE` | `CIL-RE-001` | `Elevated Creatinine` | `PENDING_CLARIFICATION` |
