# Day 3 Preliminary AE Coding Validation Report & Draft Model Card

**Project:** RayzeBio Clinical Intelligence Layer (`cil-safety`, Study `RZ-SIM-001`)  
**Owner:** Mehraab Singh (Team Lead & ML Owner)  
**Date:** 2026-11-26  
**Branch:** `feature/ae-coding-model`  
**Evaluation Scope:** **DEVELOPMENT VALIDATION ONLY** *(Independent locked test evaluation on ≥ 300 hand-labelled non-AI verbatims remains PENDING)*

> [!CAUTION]
> **Provisional & Non-Clinical Notice:**  
> All development training/validation rows are synthetic examples mapped to the original non-MedDRA `CIL-*` demonstration dictionary (`is_ai_generated=True`, `is_human_verified=False`). These results **must not** be presented as final Day 4 independent test metrics or as clinical validation.

---

## 1. Development Dataset & Leakage Controls

- **Module:** [`services/cil-safety/ml/evaluation/ae_dataset.py`](../services/cil-safety/ml/evaluation/ae_dataset.py) (seeded deterministically with `seed=42`)
- **Label space:** **100** `CIL-*` preferred clinical terms across **13** SOCs (`dictionary_data.json`, 543 unique lookup strings / 546 entries).
- **Training set (`SplitType.TRAIN`):** **2,435** examples across all `100` classes (`dictionary_seed` + controlled formatting/casing/whitespace/spelling/wrapper/anatomical-swap/1-edit typo augmentations; ambiguous standalone abbreviations such as `"PE"`, `"DVT"`, `"N/V"` excluded from single-class positive training).
- **Validation set (`SplitType.VALIDATION`):** **299** unseen held-out clinical paraphrase examples across all `100` classes + **20** dedicated safety-gate cases (`4` negated, `4` uncertain, `8` ambiguous/compound, `4` out-of-distribution/unknown).
- **Zero Leakage Verification (`NEAR_DUPLICATE_THRESHOLD = 0.90`):**
  - `val_vs_train_leaks = 0`
  - `val_vs_dict_leaks = 0` (no validation phrase exists in dictionary lookup resources or within RapidFuzz similarity `>= 0.90` of any dictionary string)
  - `TEST_LOCKED` count = `0` (`check_locked_test_readiness()` explicitly reports `ready=False` pending ≥ 300 human-verified independent verbatims).

---

## 2. Candidate Model Comparison (Development Validation Only)

Evaluated via [`services/cil-safety/ml/evaluation/ae_eval.py`](../services/cil-safety/ml/evaluation/ae_eval.py) on identical `299` held-out validation items + `20` safety-gate cases:

| Metric | RapidFuzz Baseline (`token_set_ratio`) | TF-IDF + Logistic Regression (`CIL-AE-TFIDF-LR-v0.3-DEMO`) |
| :--- | :--- | :--- |
| **Top-1 Validation Accuracy** | `56.19%` | **`70.90%`** |
| **Top-3 Validation Accuracy** | `74.25%` | **`83.28%`** |
| **Macro Precision** | `67.15%` | **`75.99%`** |
| **Macro Recall** | `56.00%` | **`71.67%`** |
| **Macro F1** | `57.62%` | **`71.42%`** |
| **Weighted F1** | `57.81%` | **`71.22%`** |
| **Batch Inference Latency** | `0.6611 ms/item` | **`0.1376 ms/item`** (~4.8× faster) |
| **Single Inference Latency** | `0.6438 ms/item` | `0.6570 ms/item` |
| **Selected Auto-Code Threshold** | `0.85` (lexical similarity, **not** calibrated probability) | **`0.95`** (validated on `VALIDATION` only) |
| **Auto-Coding Coverage (unseen paraphrases)** | `11.37%` (`34/299`) | **`26.76%`** (`80/299`) |
| **Human-Review Rate (unseen paraphrases)** | `88.63%` | `73.24%` |
| **Accuracy Among Auto-Coded Items** | `100.00%` (`34/34`, `0` err) | `97.50%` (`78/80`, `2` err) |
| **Safety Gate Pass Rate** | `19/20` (`0` false auto-codes) | **`20/20`** (`0` false auto-codes) |

### Selected Candidate & Rationale
**Selected:** `TF-IDF + Logistic Regression` (`CIL-AE-TFIDF-LR-v0.3-DEMO`).
- Feature pipeline: character n-grams `char_wb` (`ngram_range=(3, 5)`, `sublinear_tf=True`, `max_features=12000` -> `7,182` active n-grams).
- Classifier: Multiclass `LogisticRegression(C=8.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=42)` (converged cleanly in `19` iterations with `0` warnings).
- Calibration: Out-of-fold `StratifiedGroupKFold` temperature scaling fitted strictly on `TRAIN` (`T = 0.650006`).
- Outperforms the best RapidFuzz scorer across Top-1 (`+14.71 pts`), Top-3 (`+9.03 pts`), Macro F1 (`+13.80 pts`), auto-coding coverage (`+15.39 pts`), safety pass (`20/20`), and batch throughput.

*(Note: When scored on the `611` trial-style noisy verbatims in `data/synthetic/ae.csv` without inspecting ground truth labels, `AECoder` outputs `531` `AUTO_CODED` (86.9%), `49` `REVIEW_REQUIRED` (8.0%), and `31` `AMBIGUOUS` (5.1%).)*

---

## 3. Confidence Threshold Sweep & Trade-off (Classifier on `VALIDATION`)

| Threshold | Auto-Coded (`n/299`) | Auto-Coding Coverage | Human-Review Rate | Auto-Coded Accuracy | Incorrect Auto-Coded | Safety False Auto-Codes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `219` | `73.24%` | `26.76%` | `83.11%` | `37` | `0` |
| `0.60` | `200` | `66.89%` | `33.11%` | `86.50%` | `27` | `0` |
| `0.70` | `183` | `61.20%` | `38.80%` | `89.62%` | `19` | `0` |
| `0.80` | `157` | `52.51%` | `47.49%` | `91.08%` | `14` | `0` |
| `0.85` | `144` | `48.16%` | `51.84%` | `91.67%` | `12` | `0` |
| `0.90` | `116` | `38.80%` | `61.20%` | `93.97%` | `7` | `0` |
| **`0.95`** | **`80`** | **`26.76%`** | **`73.24%`** | **`97.50%`** | **`2`** | **`0`** |

Because `VALIDATION` strictly excludes exact/near-duplicate dictionary lookups (`similarity < 0.90`), selecting threshold **`0.95`** enforces the `>= 0.95` auto-coded accuracy floor safely (`97.50%`) while routing uncertain novel paraphrases cleanly to human review. Zero records scoring `< 0.95` ever receive `AUTO_CODED`.

---

## 4. Per-SOC Summary & Top Error Patterns (Classifier)

- Highest SOC Top-1/Top-3: `Investigations` (`100.0%` / `100.0%`), `Metabolism & Nutrition` (`83.3%` / `88.9%`), `Cardiac` (`80.0%` / `100.0%`), `Musculoskeletal` (`80.0%` / `100.0%`), `Blood & Lymphatic` (`79.5%` / `89.7%`).
- Primary remaining confusions occur between clinically adjacent entities lacking word-level medical synonyms outside training:
  - `CIL-GI-016` (*Stomatitis*) ↔ `CIL-GI-006` (*Mucositis*) (`3` confusions)
  - `CIL-AE-008` (*Thromboembolism*) ↔ `CIL-AE-010` (*Coagulopathy*) / `CIL-AE-013` (*DIC*)
  - `CIL-NS-001` (*Peripheral Neuropathy*) ↔ `CIL-NS-006` (*Peripheral Sensory Neuropathy*) ↔ `CIL-NS-009` (*Paraesthesia*)

---

## 5. Draft Model Card (Pre-Test-Lock)

- **Model ID:** `CIL-AE-TFIDF-LR-v0.3-DEMO`
- **Intended Use:** Assisted non-clinical safety demonstration coding of synthetic trial AE verbatims into 100 internal `CIL-*` concepts with human-in-the-loop review queuing.
- **Not Intended For:** Clinical diagnosis, production pharmacovigilance, regulatory submissions, or replacing MedDRA coding workflows.
- **Artifact Format:** Pickle-free `weights.npz` (`1.63 MB`) + `metadata.json` (`144 KB`) + `manifest.sha256.json` (`265 B`) under `services/cil-safety/ml/models/artifacts/ae_tfidf_logreg/`.
- **Pending Day 4 Work:** Collection and dual-annotator cross-adjudication of ≥ 300 genuinely hand-labelled `TEST_LOCKED` verbatims (`annotation_template.csv` + `check_locked_test_readiness()`) followed by final one-time benchmark evaluation.
