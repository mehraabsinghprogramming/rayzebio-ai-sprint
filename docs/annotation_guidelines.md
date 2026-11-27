# RayzeBio CIL-Safety ML — Evaluation & Annotation Guidelines

| Field | Value |
|---|---|
| **Document ID** | CIL-DOC-ANNOT-001 |
| **Date** | 2026-11-25 |
| **Author** | Mehraab Singh (ML Owner) |
| **Annotators / Reviewers** | Mehraab Singh (ML Owner) & Tanmay (Service Owner) |
| **Related Code** | `services/cil-safety/ml/evaluation/plan.py`, `services/cil-safety/ml/evaluation/annotation_template.csv` |
| **Terminology Reference** | `services/cil-safety/ml/terminology/dictionary_data.json` (Original `CIL-*` terms — **NOT MedDRA**) |

> [!IMPORTANT]
> **Non-MedDRA & No-Leakage Policy**
> - All `gold_term_id` values in this project reference internal **`CIL-*` preferred clinical term IDs** from our original demonstration dictionary (`services/cil-safety/ml/terminology/dictionary_data.json`), **NOT** MedDRA codes.
> - **AI-generated / auto-coded labels (`is_ai_generated=True`) MUST NEVER be counted as `is_human_verified=True` without independent human review and adjudicator sign-off.**
> - `TEST_LOCKED` verbatims must never be added to dictionary synonyms, training data, or threshold-tuning runs.

---

## 1. Dataset Split Policy & Target Sizes

Evaluation follows the strict 3-way split architecture defined in `services/cil-safety/ml/evaluation/plan.py`:

| Split (`SplitType`) | Target Fraction | Purpose | Permitted Uses | Prohibited Uses |
|---|---|---|---|---|
| `TRAIN` | ~60% (`TRAIN_FRACTION = 0.60`) | Model development | Fitting TF-IDF + Logistic Regression models, error analysis | Threshold calibration for `AUTO_CODED`; final benchmark reporting |
| `VALIDATION` | ~20% (`VAL_FRACTION = 0.20`) | Confidence threshold calibration | Selecting `AUTO_CODE_THRESHOLD` maximising coverage at `top-1 accuracy >= 0.95` | Model hyperparameter overfitting; dictionary expansion from test cases |
| `TEST_LOCKED` | ~20% (`TEST_FRACTION = 0.20`), **minimum 300 hand-labelled verbatims** (`MIN_TEST_SET_SIZE = 300`) | Final held-out evaluation | One-time benchmark evaluation (`top-1`, `top-3` accuracy, per-class F1, coverage, review rate) | **Training, threshold tuning, synonym curation, or prompt/rule engineering** |
| `AWAITING_ANNOTATION` | Unassigned | Staging queue | Pending annotation rows in `annotation_template.csv` | **Excluded from all metrics and model training** |

### Target Evaluation Metrics (`plan.py`)
- **Top-1 Accuracy at `AUTO_CODED` threshold:** target `>= 0.95` (`TARGET_TOP1_ACCURACY`)
- **Top-3 Accuracy (overall):** target `>= 0.98` (`TARGET_TOP3_ACCURACY`)
- **Auto-Coding Coverage (`AUTO_CODED` fraction):** target `>= 0.70` (`TARGET_AUTO_CODING_COVERAGE`), keeping human-review rate `<= 0.30` (`MAX_HUMAN_REVIEW_RATE`)
- **Per-Class / Per-SOC F1** and **Reconciliation Precision / Recall** (evaluated separately against planted gaps in `data/ground_truth/ground_truth_metadata.json`, never passed as model input)

---

## 2. Schema of `annotation_template.csv`

Template path: `services/cil-safety/ml/evaluation/annotation_template.csv`

| Column | Type / Allowed Values | Required When | Description |
|---|---|---|---|
| `verbatim` | `str` | Always | Raw AE verbatim text (preserve exact casing/punctuation/whitespace as recorded) |
| `annotator_id` | `str` (`"mehraab"`, `"tanmay"`, or `"AWAITING"`) | Always | Identifier of the primary human annotator; `"AWAITING"` until claimed |
| `gold_term_id` | `str` (`CIL-*` ID) or empty | When annotated | Internal `CIL-*` Preferred Term ID from `dictionary_data.json` (leave empty if unmappable or awaiting) |
| `gold_preferred_term` | `str` or empty | When `gold_term_id` set | Exact `preferred_term` string matching `gold_term_id` in `dictionary_data.json` |
| `split` | `TRAIN`, `VALIDATION`, `TEST_LOCKED`, `AWAITING_ANNOTATION` | Always | Partition assignment; starts as `AWAITING_ANNOTATION` until leakage check passes |
| `is_ai_generated` | `True` / `False` | Always | `True` if an ML baseline pre-populated a candidate suggestion; `False` if human-authored from scratch |
| `is_human_verified` | `True` / `False` | Always | `True` **ONLY** after independent human review & adjudicator sign-off (never automatically `True`) |
| `annotation_date` | `YYYY-MM-DD` (ISO 8601) or empty | When verified | Date human verification / adjudication completed |
| `ambiguous` | `True` / `False` | Always | `True` for compound, polysemous, or clinically uncertain verbatims (`N/V`, `PE`, `DVT`, etc.) |
| `ambiguity_note` | `str` or empty | When `ambiguous=True` | Concise clinical explanation of competing interpretations or dictionary gap |
| `notes` | `str` or empty | Optional | Context notes (e.g., spelling variant, embedded grade, SOC rationale) |

---

## 3. Team Workflow: Mehraab Singh & Tanmay

To ensure unbiased evaluation and prevent single-annotator drift or rubber-stamping, **both** team members participate in a structured **Annotator + Adjudicator** workflow.

### 3.1 Role Assignment

| Batch / Split | Primary Annotator | Independent Adjudicator | Rationale |
|---|---|---|---|
| **Batch A (`TRAIN` / `VALIDATION` verbatims, odd rows)** | **Mehraab Singh** (`annotator_id="mehraab"`) | **Tanmay** | Cross-check ensures ML owner's coding choices align with service/clinical expectations |
| **Batch B (`TRAIN` / `VALIDATION` verbatims, even rows)** | **Tanmay** (`annotator_id="tanmay"`) | **Mehraab Singh** | Balances workload and checks dictionary usability by non-ML-author |
| **`TEST_LOCKED` (>= 300 hand-labelled verbatims)** | **Independent dual-pass** (Mehraab labels 150+ rows in `batch_mehraab.csv`; Tanmay labels 150+ rows in `batch_tanmay.csv` with `is_ai_generated=False`, drawn from independent clinical phrasing rather than copying dictionary synonyms) | **Cross-adjudication** (each adjudicates the other's `ambiguous=True`, out-of-dictionary, and a >=20% random audit slice before merging into locked manifest) | Eliminates self-confirmation, avoids synonym memorisation, and guarantees zero AI pre-fill bias in the one-time locked benchmark |

> [!WARNING]
> **Hard Prohibition on Unverified AI Labels**
> - If a workflow pre-populates a draft label from RapidFuzz or a model (`is_ai_generated=True`), it is strictly a *draft hint* for `TRAIN`/`VALIDATION` triage only.
> - **Never** set `is_human_verified=True` without an actual human inspecting the verbatim against `dictionary_data.json` and logging their `annotator_id` and `annotation_date`.
> - For `TEST_LOCKED`, **do not pre-fill predictions** (`is_ai_generated=False` mandatory): annotators must read the raw verbatim and select the `CIL-*` term directly from `dictionary_data.json` so metrics measure true human-ground-truth accuracy rather than confirmation bias.

### 3.2 Step-by-Step Instructions for Completing `annotation_template.csv`

1. **Locate the authoritative dictionary:** Open `services/cil-safety/ml/terminology/dictionary_data.json` (generated from `dictionary.py`) to look up valid `term_id` (`CIL-*`), `preferred_term`, `soc`, and `ambiguous` flags. Never invent a `term_id` or copy an 8-digit MedDRA code.
2. **Claim rows in `annotation_template.csv`:**
   - Work in a copy or designated batch branch/PR coordinated with the team so Mehraab and Tanmay do not edit the same rows concurrently.
   - Replace `annotator_id = "AWAITING"` with `"mehraab"` or `"tanmay"`.
3. **Code the verbatim (Primary Annotator):**
   - **Normalise mentally without altering `verbatim`:** Do not edit the raw `verbatim` string (keep `"  nausea  "`, `"FATIGUE"`, `"thrombocytopaenia"` intact).
   - **Check for embedded modifiers:** For strings like `"Grade 3 anemia"`, code to the clinical concept (`CIL-AE-004`, `"Anaemia"`) and note in `notes` that severity (`Grade 3`) belongs in `AETOXGR`, not the PT.
   - **Check Investigations vs. Clinical Disorder SOCs:**
     - `"decreased neutrophil count"` / `"neutrophil count decreased"` → match the *Investigations* term if present in `dictionary_data.json`, or *Neutropenia* (`CIL-AE-002`) if mapped clinically — follow the dictionary's exact `preferred_term` distinction consistently and document borderline SOC choices in `notes`.
   - **Set `ambiguous` and `ambiguity_note`:** Follow Section 4 rules below.
   - **Leave `is_human_verified=False`** if you are the Primary Annotator and the row is `ambiguous=True` or requires Adjudicator sign-off; otherwise record `annotation_date` (`YYYY-MM-DD`).
4. **Adjudicate (Independent Adjudicator):**
   - The second team member reviews **all** rows where `ambiguous=True`, **all** rows with empty `gold_term_id` (possible out-of-dictionary / garbage strings), and at least 20% of routine rows.
   - Resolve any disagreement via discussion recorded in `notes`, verify `gold_term_id` matches `gold_preferred_term` in `dictionary_data.json`, and set `is_human_verified=True` and `annotation_date=YYYY-MM-DD`.
5. **Run Leakage & Integrity Check (before assigning `TEST_LOCKED`):**
   - Never assign `split` manually before running the `rapidfuzz` near-duplicate check (Section 5).

---

## 4. Coding Rules for Ambiguous & Edge-Case Verbatims

### 4.1 Compound & Polysemous Abbreviations (`N/V`, `PE`, `DVT`)

| Verbatim Example | Issue Type | Required `ambiguous` | Required `ambiguity_note` & Coding Rule |
|---|---|---|---|
| **`N/V`** (or `N&V`, `nausea/vomiting`, `fatigue/weakness`) | **Compound Multi-Event** | `True` | Mark `ambiguous=True`. Note: *"Compound multi-event abbreviation — may map to CIL-GI-003 (Nausea and Vomiting) or split into CIL-GI-001 (Nausea) + CIL-GI-002 (Vomiting); see clarifications.md Q4."* Never silently drop one symptom; escalate to Adjudicator for single vs. dual AE handling. |
| **`PE`** | **Polysemous Abbreviation** | `True` | In `dictionary_data.json`, `'PE'` collides across `CIL-RS-004` (*Pleural Effusion*), `CIL-RS-005` (*Pulmonary Embolism*), and `CIL-AE-008` (*Thromboembolism*) — and clinically can also mean *Physical Examination*. **NEVER guess one meaning from `'PE'` alone.** Mark `ambiguous=True`, leave `gold_term_id` empty unless clinical context confirms the diagnosis, record competing `CIL-*` IDs in `ambiguity_note`, and route to Adjudicator / site query. |
| **`DVT`** | **Overlapping / Site-Specific Shorthand** | `True` (when uncontextualised) | `'DVT'` maps primarily to `CIL-VA-003` (*Deep Vein Thrombosis*, Vascular Disorders) but also collides with `CIL-AE-008` (*Thromboembolism*, `ambiguous=True`) in `dictionary_data.json`. When recorded as bare `'DVT'`, mark `ambiguous=True` (noting *"DVT maps to CIL-VA-003 Deep Vein Thrombosis vs. broader CIL-AE-008 Thromboembolism — prefer specific PT CIL-VA-003 after adjudicator verification"*) and confirm via Adjudicator rather than auto-coding silently. |

### 4.2 Other Edge Cases

| Case | Rule |
|---|---|
| **Spelling variants & typos** (`thrombocytopaenia`, `neutropnea`, `anemiaa`, `diarhea`) | `ambiguous=False` when intended concept is unambiguous; code to canonical `CIL-*` PT (e.g., *Thrombocytopenia*, *Neutropenia*, *Anaemia*, *Diarrhoea*) and note `spelling_variant/typo` in `notes`. |
| **Uninterpretable / garbage verbatims** (`"some weird symptom XYZ"`, `"test entry"`, `"asdf"`) | Leave `gold_term_id` and `gold_preferred_term` **empty**, set `ambiguous=True`, `ambiguity_note="Uninterpretable / out-of-scope verbatim — expect REVIEW_REQUIRED with no confident match"`. |
| **Preferred term level vs. lower-level phrasing** (e.g., `"peripheral neuropathy"` vs. `"tingling in hands"`) | Always select the **Preferred Term (`preferred_term`)** in `dictionary_data.json`, not a raw synonym string (`gold_preferred_term` must match `dictionary_data.json` verbatim). |

---

## 5. Leakage Prevention & Locking Protocol

Data leakage silently inflates top-1 accuracy and invalidates confidence threshold calibration. Both team members must enforce all four leakage barriers:

1. **Zero `TEST_LOCKED` → Dictionary Contamination:**
   - Never copy misspellings, abbreviations, or phrasing discovered in `TEST_LOCKED` into `dictionary.py` (`synonyms`, `abbreviations`, `spelling_variants`) or preprocessing expansion tables.
   - Dictionary enrichment may inspect **only** `TRAIN` error patterns and general clinical knowledge established *before* test-set curation.
2. **Zero `TEST_LOCKED` → Training or Threshold Tuning:**
   - Only `split == "TRAIN"` may be used to fit TF-IDF / Logistic Regression weights.
   - Only `split == "VALIDATION"` may be used to choose `AUTO_CODE_THRESHOLD` / `REVIEW_THRESHOLD`.
3. **Mandatory `rapidfuzz` Near-Duplicate Check Before Locking:**
   - Before freezing `TEST_LOCKED`, run `detect_near_duplicates()` and `validate_split_integrity()` from `services/cil-safety/ml/evaluation/plan.py` (threshold `NEAR_DUPLICATE_THRESHOLD = 0.90` on normalised strings):
     - **Cross-split check:** Verify **zero** exact duplicates or `rapidfuzz` similarity `>= 0.90` pairs span `TEST_LOCKED` and `TRAIN`/`VALIDATION` (e.g., `"  nausea  "` in `TRAIN` and `"Nausea"` in `TEST_LOCKED` must NOT be split across train and test — assign near-duplicate clusters to the *same* split).
     - **Dictionary-string check:** Verify whether `TEST_LOCKED` contains only verbatim strings that are genuinely unseen vs. exact/near-duplicate dictionary lookup strings (`dictionary_strings`), reporting any overlap explicitly via `validate_split_integrity()` so headline generalisation accuracy is never confounded by exact dictionary memorisation.
     - **Verification gate:** Confirm 100% of `TEST_LOCKED` rows satisfy `is_human_verified == True`, `is_ai_generated == False`, and `len(test_locked) >= 300` via `check_locked_test_readiness()`.
4. **Immutable One-Time Lock:**
   - Once `check_locked_test_readiness()` passes and both Mehraab and Tanmay sign off, freeze the `TEST_LOCKED` file hash / manifest. Never re-label, drop, move `TEST_LOCKED` rows, or use `TEST_LOCKED` for iterative model tuning or threshold selection (confidence thresholds are selected strictly on `VALIDATION`); if the dataset is ever expanded, create a versioned v2 test split rather than editing v1 in place.

---

## 6. Day 4 Blinded Workbook & Locked-Test Evaluation CLI

To guarantee unbiased curation and reproducible one-shot evaluation once qualified human annotations arrive:

1. **Generate Blinded Workbook (`prepare_blinded_annotation_workbook`):**
   - Strips all model predictions, scores, and seed hints, retaining only unlabelled clinical strings plus `secondary_annotator_id` / `secondary_gold_term_id` fields for independent dual coding.
   - Automatically rejects any candidate verbatim within RapidFuzz similarity `>= 0.90` of `TERM_DICTIONARY`, `TRAIN`, `DEV_BENCHMARK_V1`, or `DEV_HOLDOUT_V2`.
2. **Execute Readiness Check & Frozen Evaluation (`run_locked_test_eval.py`):**
   ```bash
   PYTHONPATH=services/cil-safety .venv/bin/python services/cil-safety/ml/evaluation/run_locked_test_eval.py \
     --annotations-csv <path_to_human_verified_csv> \
     --report-json docs/locked_test_evaluation.json
   ```
   - Exits cleanly with status code **`2`** (`PENDING_HUMAN_ANNOTATIONS`) whenever `TEST_LOCKED` has `< 300` human-verified (`is_human_verified=True`, `is_ai_generated=False`) non-leaking rows.
   - Computes inter-annotator agreement (**Cohen's kappa**) over dual-coded pairs and stamps `annotations_sha256` into the locked output JSON when `check_locked_test_readiness()` passes.
