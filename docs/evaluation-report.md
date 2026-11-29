# RayzeBio CIL (`cil-safety`) — Day 4 ML Evaluation & Safety Report

**Project:** Clinical Intelligence Layer (CIL) — Fictional Demonstration Study `RZ-SIM-001`  
**Owner:** Mehraab Singh (Team Lead & ML Owner)  
**Date:** Friday, 27 November 2026 (Day 4 of Sprint)  
**Production Champion Artifact:** `CIL-AE-HYBRID-v0.4-DEMO` ([ae_hybrid_v04](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/models/artifacts/ae_hybrid_v04/metadata.json))

> [!IMPORTANT]
> **Evaluation Governance & Honest Scope Boundary:**  
> All quantitative AE coding results below reflect internal synthetic development benchmarks (`DEV_BENCHMARK_V1`, `n=299`) and a secondary synthetic development holdout (`DEV_HOLDOUT_V2`, `n=200`) evaluated with deterministic seed `42` on the fictional 100-term demonstration dictionary (`CIL-ML-v0.1-DEMO`).  
> **Important Methodological Note on `DEV_HOLDOUT_V2`:** `DEV_HOLDOUT_V2` is **not** an independent or truly untouched holdout because its normalised strings were included in `forbidden_val_norms` when filtering synthetic `TRAIN` variants in `ae_dataset.py` (influencing training-data filtering). Only `TEST_LOCKED` represents truly independent evaluation.  
> **`TEST_LOCKED` remains strictly empty (`0` rows; `status = PENDING_HUMAN_ANNOTATIONS`)** pending `>= 300` genuinely hand-labelled, non-AI clinical verbatims verified by qualified coders (`is_ai_generated=False`, `is_human_verified=True`). No synthetic or AI-generated annotations are promoted to final locked testing.

---

## 1. Executive Summary (Day 3 -> Day 4 Progression)

On secondary filtered-disjoint development holdout **`DEV_HOLDOUT_V2` (`n=200`, 2 clinical paraphrases per all 100 terms; excluded from `TRAIN` filtering, not causally independent)**:
- **Top-1 Accuracy:** improved from **`54.00%`** (`RapidFuzz`) and **`65.50%`** (`Day 3 TF-IDF + LogReg v0.3`) to **`70.00%`** (`+4.50 pp` over Day 3, `+16.00 pp` over RapidFuzz).
- **Top-3 Recall:** improved from **`66.50%`** (`RapidFuzz`) and **`78.50%`** (`Day 3 v0.3`) to **`83.00%`** (`+4.50 pp` over Day 3, `+16.50 pp` over RapidFuzz).
- **Macro F1:** improved from **`55.12%`** (`RapidFuzz`) and **`66.20%`** (`Day 3 v0.3`) to **`67.67%`**.
- **Calibration (`DEV_HOLDOUT_V2`):** Expected Calibration Error (`Top-1 ECE`) reduced from **`0.0970`** to **`0.0682`** (`-29.7%` error reduction), and Multi-class NLL improved from **`1.5882`** to **`1.5057`**.
- **Auto-Coding Precision & Coverage (`threshold = 0.90`, locked from `DEV_BENCHMARK_V1`):** achieved **`97.83%`** auto-coded precision (only `1` error at `23.00%` coverage on `V2`) and **`98.00%`** precision at **`33.44%`** coverage on `V1` (compared to Day 3's `26.42%–26.76%` coverage at `97.47%–97.50%`).
- **Clinical Safety Guardrails:** **`36/36` (`100%`)** adversarial edge cases passed with **`0` false `AUTO_CODED` events** across negation, double/partial negation, mixed CTCAE grade+negation, historical/resolved events, uncertainty/rule-out, delimited multi-events, polysemy, prompt injection, and out-of-distribution inputs.
- **Deterministic Lab Grading & Reconciliation Readiness:** All **`56` hand-built boundary/conversion test cases** (`>= 40` required), Creatinine `CTCAEGrade.PENDING (-2)` safeguard, Haemoglobin Grade 4 disablement, exact `Decimal` precision, full `lb.csv` (`2,400` rows -> `45` severe G3+ / `15` gaps / `30` matched / `480` PENDING), and all **`9` edge-case reconciliation scenarios** passed automated verification.

---

## 2. Dataset Architecture & Anti-Leakage Safeguards

| Split / Dataset | Count | Classes | Purpose & Governance | Leakage Audit (`RapidFuzz < 0.90` & `< 0.85`) |
| --- | ---: | ---: | --- | --- |
| `TERM_DICTIONARY` (`dictionary_data.json`) | 100 terms / 546 strings | 100 | Fictional demonstration dictionary spanning 13 SOCs | Baseline reference terminology |
| `TRAIN` (`build_ae_development_dataset`) | 3,218 | 100 | Algorithmic dictionary-seeded compositions, UK/US spelling & root swaps (zero hand-written val echoes) | Zero `>= 0.85` leaks vs V1 & V2 |
| `DEV_BENCHMARK_V1` (`VALIDATION_PARAPHRASES`) | 299 | 100 | Primary development error analysis, candidate selection & threshold calibration | `val_vs_train=0`, `val_vs_dict=0` |
| `DEV_HOLDOUT_V2` (`VALIDATION_HOLDOUT_V2_PARAPHRASES`) | 200 | 100 | Secondary development holdout used during `TRAIN` near-duplicate exclusion (`forbidden_val_norms`); evaluated at `V1`-selected thresholds (not causally independent) | `val_vs_train=0`, `val_vs_dict=0`, `v1_vs_v2=0` |
| `SAFETY_VALIDATION_CASES` | 36 | N/A | Negation, double negation, mixed grade+negation, uncertainty, historical, ambiguous, injection, OOD | Never eligible for `AUTO_CODED` |
| `TEST_LOCKED` (`run_locked_test_eval.py`) | **0** | 0 | Locked final human evaluation (`is_ai_generated=False`, `is_human_verified=True`, `>= 300`) | `PENDING_HUMAN_ANNOTATIONS` (exit code `2`) |

---

## 3. Day 3 Diagnostic Findings Addressed in Day 4

1. **Pre-Top-3 Truncation Bug (`min_candidate_confidence=0.15`):** Day 3 wiped `top_candidates` to `[]` whenever `top_1_conf < 0.15` even on valid in-domain paraphrases with centroid cosine `0.15–0.24`, needlessly hurting `Top-3` recall. Decoupling OOD filtering from low-confidence `REVIEW_REQUIRED` routing lifted `Top-3` by `+3–4 pp` while tightening `word_hits == 0` OOD rejection (`min_cosine_ood=0.155`, `min_rf_ood=0.435`).
2. **Template-Clone Temperature Over-Sharpening:** Day 3 grouped CV split clones derived from the same base dictionary seed into separate folds, collapsing optimal `T` to `0.65` and creating `0.995` overconfident errors (`Peripheral Sensory Neuropathy` vs `Paraesthesia`; `Stomatitis` vs `Mucositis`). Root-grouped CV (`root::{idx}`) plus diversity-regularised simplex pooling + Two-Stage consensus reranking (`T=0.85`) lowered `Top-1 ECE` on `V2` from `0.0970` to `0.0682` (`V1: 0.0498`).
3. **Single-Representation Fragility:** Combining heterogeneous signals (`char_wb (2,5)` balanced LogReg, `char (3,5)` balanced LogReg, `word (1,2) + char_wb` union LogReg, generative `MultinomialNB`, TF-IDF class centroids, dense `TruncatedSVD(180)` semantics, and length-calibrated `RapidFuzz token_set_ratio`) improved ranking accuracy, reduced calibration loss (`NLL`, `Brier`), and prevented single spurious character n-grams from triggering auto-coding.

---

## 4. Candidate Model Comparison

Metrics below are verified deterministically from [day4_ae_benchmark_summary.json](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/evaluation/day4_ae_benchmark_summary.json) (`seed=42`).

### 4.1 Primary Development Benchmark (`DEV_BENCHMARK_V1`, `n=299`)

| Candidate Model | Top-1 | Top-3 | Macro F1 | Selected Thr | Auto Cov | Auto Precision | Auto Err | Top-1 ECE | NLL | Brier | Safety | Batch ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Baseline 0: `RapidFuzz (token_set_ratio)` | 56.19% | 74.25% | 57.71% | 0.85 | 10.70% | 100.00% | 0 | 0.0913 | — | — | 35/36 | 0.66 |
| Baseline 1: `Day 3 TF-IDF+LR v0.3` | 69.90% | 82.27% | 70.62% | 0.95 | 26.42% | 97.47% | 2 | 0.0585 | 1.3453 | 0.4187 | 36/36 | 0.14 |
| Candidate A: `Char_wb (2,5) TF-IDF+LR` | **71.91%** | 85.62% | **70.90%** | 0.95 | 30.77% | 96.74% | 3 | 0.0669 | 1.3208 | 0.4051 | 36/36 | 0.15 |
| Candidate B: `Word+Char Union TF-IDF+LR` | 70.57% | 85.28% | 69.74% | 0.95 | 36.12% | 94.44% | 6 | 0.0682 | 1.3593 | 0.4191 | 36/36 | 0.16 |
| Candidate D: `Dense TruncatedSVD(180)+LR` | 67.56% | 82.61% | 66.47% | 0.95 | 32.44% | 97.94% | 2 | **0.0450** | 1.4931 | 0.4472 | 36/36 | 0.16 |
| Candidate C: `Simplex Multi-Expert Ensemble` | 71.24% | **85.95%** | 70.69% | 0.95 | 30.43% | 97.80% | 2 | 0.0606 | **1.2613** | **0.3884** | 36/36 | 0.43 |
| **Champion (E): `Two-Stage Hybrid Reranker`** | 71.24% | **85.95%** | 70.69% | **0.90** | **33.44%** | **98.00%** | 2 | 0.0498 | 1.2850 | 0.3891 | **36/36** | 0.43 |

*Note on neural sentence transformers (`Candidate D` assessment):* `torch`, `transformers`, `sentence-transformers`, and local HuggingFace model caches are absent in the project offline `.venv` (`pyproject.toml` pins lightweight NumPy/SciPy/scikit-learn/RapidFuzz CPU dependencies). Dense LSA via `TruncatedSVD(180)` provides deterministic sub-millisecond latent semantic similarity without heavyweight neural runtime bloat; dense pretrained clinical embeddings remain an honest future enhancement once a locked GPU/offline wheel environment is provisioned.

### 4.2 Secondary Filtered-Disjoint Development Holdout (`DEV_HOLDOUT_V2`, `n=200`, Threshold Frozen from `V1`)

*(Note: `DEV_HOLDOUT_V2` is stored under the legacy JSON key `"v2_untouched_holdout"` in `day4_ae_benchmark_summary.json`, but is a filtered-disjoint development split rather than an independent holdout because it participated in `TRAIN` deduplication filtering.)*

| Candidate Model | Top-1 | Top-3 | Macro F1 | Applied Thr | Auto Cov | Auto Precision | Auto Err | Top-1 ECE | NLL | Brier | Safety |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline 0: `RapidFuzz (token_set_ratio)` | 54.00% | 66.50% | 55.12% | 0.85 | 3.50% | 100.00% | 0 | 0.0422 | — | — | 35/36 |
| Baseline 1: `Day 3 TF-IDF+LR v0.3` | 65.50% | 78.50% | 66.20% | 0.90 | 22.50% | 97.78% | 1 | 0.0970 | 1.5882 | 0.4688 | 36/36 |
| Candidate A: `Char_wb (2,5) TF-IDF+LR` | 69.00% | 80.50% | 66.81% | 0.95 | 17.00% | 97.06% | 1 | 0.0787 | 1.5199 | 0.4459 | 36/36 |
| Candidate B: `Word+Char Union TF-IDF+LR` | 68.00% | 81.00% | 65.58% | 0.95 | 20.50% | 97.56% | 1 | 0.0613 | 1.5497 | 0.4583 | 36/36 |
| Candidate D: `Dense TruncatedSVD(180)+LR` | 63.00% | 77.50% | 60.03% | 0.95 | 24.00% | 95.83% | 2 | 0.0681 | 1.7988 | 0.5343 | 36/36 |
| Candidate C: `Simplex Multi-Expert Ensemble` | **70.00%** | **83.50%** | **67.67%** | 0.95 | 21.00% | 97.62% | 1 | **0.0607** | **1.4685** | **0.4332** | 36/36 |
| **Champion (E): `Two-Stage Hybrid Reranker`** | **70.00%** | 83.00% | **67.67%** | **0.90** | **23.00%** | **97.83%** | **1** | 0.0682 | 1.5057 | 0.4340 | **36/36** |

---

## 5. Champion (`Candidate E`) Detailed Analysis

### 5.1 Learned Multi-Expert Simplex Weights & Stage-2 Consensus
- `lr_char_wb`: `0.2891` | `lr_char_raw`: `0.1959` | `nb_union`: `0.1562` | `lr_union`: `0.1351` | `svd_dense_lr`: `0.1261` | `centroid_cos`: `0.0576` | `rapidfuzz_tset`: `0.0400`
- Calibrated temperature: `T = 0.85` (shortlist `k = 15`, consensus bonus `0.08`).
- Single-call CPU latency: **`2.94 ms/item`** (`V1`) / **`2.91 ms/item`** (`V2`); Batch CPU latency: **`0.43 ms/item`**.

### 5.2 Per-SOC Breakdown (`DEV_BENCHMARK_V1`, `n=299`)
- **Top performers (Top-3 / Top-1):** Investigations (`100.0%` / `100.0%`, `n=21`), Cardiac Disorders (`100.0%` Top-3 / `80.0%` Top-1, `n=15`), Infections & Infestations (`100.0%` Top-3 / `73.33%` Top-1, `n=15`), Musculoskeletal (`100.0%` Top-3 / `80.0%` Top-1, `n=15`), Metabolism (`94.44%` Top-3, `n=18`), Skin (`93.33%` Top-3, `n=15`), Blood & Lymphatic (`89.74%` Top-3 / `79.49%` Top-1, `n=39`), Respiratory (`83.33%` Top-1 & Top-3, `n=18`).
- **Remaining Hardest SOC Confusions:** Oral mucosal overlap (`CIL-GI-016` Stomatitis vs `CIL-GI-006` Mucositis: `3` errors), Sensory neuropathy overlap (`CIL-NS-001` vs `CIL-NS-006` vs `CIL-NS-009`: `4` errors), Composite syndrome collapse (`CIL-GI-003` Nausea and Vomiting -> `CIL-GI-002` Vomiting: `2` errors), Dehydration vs Dry Skin (`2` errors). All such low-margin cases route cleanly to `CONFLICT` or `REVIEW_REQUIRED` (`<= 2` total errors at `t=0.90`).

### 5.3 Confidence Threshold Sweep (`Candidate E`, `V1`)

| Threshold | Auto Coverage | Auto-Coded Count | Auto Precision | Incorrect Auto-Coded | Safety False Auto |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.75` | 62.88% | 188 | 89.36% | 20 | 0 |
| `0.80` | 55.18% | 165 | 92.12% | 13 | 0 |
| `0.85` | 47.16% | 141 | 92.91% | 10 | 0 |
| **`0.90` (Frozen)** | **33.44%** | **100** | **98.00%** | **2** | **0** |
| `0.95` | 21.74% | 65 | 98.46% | 1 | 0 |

---

## 6. Deterministic Laboratory Grading & Reconciliation Readiness Verification

1. **Laboratory Normalisation & Toxicity Grading (`services/cil-safety/ml/lab/`):**
   - Verified **`56` hand-built boundary & unit-conversion test cases** (`19` Platelets, `13` Neutrophils, `11` Lymphocytes, `13` Haemoglobin) using exact `Decimal` scaling across ASCII and Unicode units (`10^9/L`, `10^3/uL`, `10^3/µL`, `K/uL`, `G/L`, `/uL`, `/µL`, `/mm³`, `cells/µL`, `g/dL`, `g/L`).
   - Verified Haemoglobin **never** assigns Grade 4 (even at `0.0 g/dL` -> `GRADE_3` + `requires_clinical_review=True`), Creatinine **always** returns `CTCAEGrade.PENDING (-2)` with `PENDING_CLARIFICATION`, contradictory `LLN`/`ULN` return `UNKNOWN (-1)`, and batch grading over `data/synthetic/lb.csv` (`2,400` rows) isolates **`45` Grade `>= 3` records**, **`5` Grade `2` records**, and **`480` `PENDING` Creatinine records**.
2. **Reconciliation Evaluation Readiness (`reconciliation_eval.py` & [reconciliation_scenarios.json](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/ml-proposed-contracts/fixtures/reconciliation_scenarios.json)):**
   - Verified all **9 canonical reconciliation edge-case scenarios**: `REC-01` exact `+7d` boundary match, `REC-02` `+8d` out-of-window miss, `REC-03` wrong AE term, `REC-04` wrong `USUBJID`, `REC-05` multiple abnormal labs to one AE, `REC-06` ongoing AE (`AEONGO='Y'`, empty `AEENDTC`) overlapping subsequent severe lab, `REC-07` partial `YYYY-MM` date preservation, `REC-08` ambiguous/uncoded AE (`CODED_TERM_ID=None`), and `REC-09` Creatinine `PENDING (-2)` exclusion.
   - Verified full-denominator scorer `score_reconciliation_predictions` across ALL `45` severe G3+ `lb.csv` rows (`15` planted gaps + `30` matched) and confirmed automatic failure flags when an external engine omits denominator rows or flags gaps on `PENDING` Creatinine rows.

---

## 7. Artifact Integrity & Reproducibility

- **Frozen Production Artifact:** [ae_hybrid_v04](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/models/artifacts/ae_hybrid_v04) (`manifest.sha256.json`, `metadata.json`, `weights.npz`; zero `.pkl`/`.joblib` files; loaded strictly with `allow_pickle=False`).
  - `weights.npz` SHA-256: `700f30aa6be47dd2d36e916d03282511548ccaf3477f0039d595581f64291bd2`
  - `metadata.json` SHA-256: `0a276fbb3fe596276842eb2a3104d469abc4a12ecd956b44a2f9bc5b9d018727`
  - `dictionary_sha256`: `5f8c30170fb5abc4acad7524efaca1c0ff518bdaf405c251c59b677f31a24ba2`
- **Legacy Baseline Artifact Preserved:** [ae_tfidf_logreg](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/models/artifacts/ae_tfidf_logreg) (`CIL-AE-TFIDF-LR-v0.3-DEMO`).
- **Reproduction Commands (Python `3.11.18`):**
  ```bash
  PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/ae_coding/train.py --seed 42 --mode day4 --report-json services/cil-safety/ml/evaluation/day4_ae_benchmark_summary.json
  .venv/bin/python -m pytest services/cil-safety/ml/tests/ -v --cov=services/cil-safety/ml --cov-report=term-missing
  PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/evaluation/run_locked_test_eval.py
  ```

---

## 8. Open Dependencies & Remaining Gaps

1. **`TEST_LOCKED` Final Human Evaluation (`>= 300` rows):** Blocked pending collection of qualified human clinical annotations via [run_locked_test_eval.py](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/services/cil-safety/ml/evaluation/run_locked_test_eval.py).
2. ~~Tanmay's Backend Service Components (Pending External Delivery)~~ — **Delivered** (PR #10 merged 30 Nov; follow-up in `feature/cil-service-final`): FastAPI service, SQLite persistence, JWT/RBAC, append-only audit, reconciliation engine, timeline/summary/flags APIs, Docker Compose. Reconciliation results are in §9 below.
3. **Open Clinical Specification Clarifications ([clarifications.md](file:///Users/mehraabsingh/Desktop/CIL(TEAMB)/docs/clarifications.md)):** Creatinine ULN-fold CTCAE thresholds (`Q1`), formal AE/Lab temporal matching exceptions (`Q2`), MedDRA licensing (`Q3`), compound verbatim splitting (`Q4`), and Haemoglobin Grade 4 clinical criteria remain unresolved pending sponsor sign-off.

---

## 9. Reconciliation Engine Evaluation (Service Owner — Tanmay, 2026-11-30)

**What is evaluated:** the production reconciliation engine (`services/cil-safety/app/reconciliation/engine.py`) running through the real service load path (CSV → ML coding/grading → SQLite → engine), scored with the ML Owner's independent scorer (`ml.evaluation.reconciliation_eval.score_reconciliation_predictions`) over the **full denominator of all severe (grade ≥ 3, non-PENDING) labs**, not only the planted positives.

**Reproduce:** `cd services/cil-safety && ../../.venv/bin/python scripts/evaluate_reconciliation.py --seed 42` → writes [`reconciliation-evaluation.json`](reconciliation-evaluation.json) (exit 1 if recall < 1.0 or a scenario fails). Model `CIL-AE-HYBRID-v0.4-DEMO`, rules `CIL-CTCAE-SPRINT-v0.3-DEMO`, window ±7 days.

**Dataset:** `lb.csv` 2,400 rows → 45 eligible severe labs (15 planted gaps, 30 with a matching AE); 480 creatinine rows excluded as `PENDING` (no thresholds, Q1); 611 AEs coded by the model (545 auto-coded, 66 routed to review).

| Scoring mode | Predicted gap = | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Strict | `UNRECONCILED_GAP` only | 15 | 0 | 0 | 30 | **1.000** | **1.000** | 1.000 |
| Flagged for review | any status sent to a human (`UNRECONCILED_GAP`, `PENDING_AE_CONFIRMATION`, `INDETERMINATE_PARTIAL_DATE`) | 15 | 3 | 0 | 27 | 0.833 | **1.000** | 0.909 |

Shared edge-case scenarios (`ml-proposed-contracts/fixtures/reconciliation_scenarios.json`): **9/9 pass**.

**Real failure / friction examples** (the 3 "flagged for review" false positives, seed 42):

| Lab | Grade | Expected AE term | Nearby AE verbatim | Model result | Why it was flagged |
|---|---|---|---|---|---|
| LB 417, neutrophils, 2024-09-18 | 4 | CIL-AE-002 Neutropenia | "neutropenic" (start 2024-09-14) | top-1 correct, confidence 0.644 → `REVIEW_REQUIRED` | Correct term, but below the 0.90 auto-code threshold, so the engine waits for physician confirmation instead of assuming a match. |
| LB 519, haemoglobin, 2024-05-16 | 3 | CIL-AE-004 Anaemia | "anemiaa" (start 2024-05-21) | top-1 correct, confidence 0.721 → `REVIEW_REQUIRED` | Misspelling lowers confidence; same as above. |
| LB 554, haemoglobin, 2024-05-16 | 3 | CIL-AE-004 Anaemia | "anemiaa" (start 2024-05-16) | top-1 correct, confidence 0.721 → `REVIEW_REQUIRED` | Same verbatim pattern at another subject. |

All three resolve to `MATCHED` once a physician confirms the code (covered by `tests/test_review_workflow.py::test_confirming_pending_code_resolves_reconciliation`, which also checks the change is audited). This is the intended safety trade-off: an unconfirmed code can never silently close a potential gap.

**Limitations of this evaluation:** the planted gaps come from the same generator as the data, so this measures correctness against the synthetic design, not real-world performance. No partial-date gaps were planted, so `INDETERMINATE_PARTIAL_DATE` is exercised only by scenario `REC-07` and unit tests.
