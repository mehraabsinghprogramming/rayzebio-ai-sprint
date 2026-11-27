# Technical Clarification Questions for Lead Developer

**Project:** RayzeBio CIL ML Sprint  
**Author:** Mehraab Singh (ML Owner)  
**Date:** 2026-11-25  
**Status:** PENDING — Awaiting responses before Day 3 implementation

---

> [!IMPORTANT]
> Each provisional default below is marked **[PROVISIONAL — PENDING APPROVAL]**.
> These defaults will be used in Day 2/3 implementation only until the lead developer
> confirms or overrides them. No production code should rely on these without written sign-off.

---

## Q1. Creatinine CTCAE Grading Thresholds

**Question:**  
What are the exact CTCAE v5 cutoff values for creatinine toxicity grading, and in which canonical unit should creatinine be expressed — `mg/dL` or `µmol/L`?  
Specifically:  
- Are cutoffs expressed as fold-over-baseline (e.g. >1.5× baseline for Grade 1) or as multiples of ULN?  
- Is a baseline creatinine value required per subject, or is a population ULN used?  
- What conversion factor should be applied for `µmol/L → mg/dL`?

**Why it matters:**  
Without confirmed thresholds and units, grading any creatinine value is impossible. All creatinine grade outputs are currently marked `CTCAEGrade.PENDING` in `services/cil-safety/ml/lab/interface.py`. This blocks Day 3 lab grading implementation.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
Creatinine grading **will not be implemented** until clarified. The system will return `CTCAEGrade.PENDING` (`-2`) and `pending_clarification=True` for all creatinine records. Canonical unit in `lab/interface.py` remains `"PENDING"` until confirmed.

---

## Q2. Partial Date Handling During Lab–AE Reconciliation

**Question:**  
How should partial lab dates be matched against AE dates?  
For example: if `LBDTC = "2024-03"` (year-month only) and `AESTDTC = "2024-03-15"`, does the lab result count as within the AE window?

**Why it matters:**  
Partial ISO 8601 dates (`YYYY-MM` or `YYYY`) are common in trial data. If the matching logic is strict (requires full `YYYY-MM-DD`), partial-date records will be systematically excluded from reconciliation — potentially underreporting lab toxicity. If inclusive, false positives are possible.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
Partial dates are matched inclusively at the coarsest granularity available without silently imputing a day of month: `LBDTC = "2024-03"` is treated as overlapping any AE window touching March 2024. Records with partial dates are flagged with `partial_date=True` in the output for downstream audit.

---

## Q3. Ongoing AE Matching (AEENDTC = null)

**Question:**  
If an AE has `AEENDTC = null` (ongoing, not resolved), should a lab result dated after `AESTDTC` be counted as temporally associated with that AE?

**Why it matters:**  
Ongoing AEs are common for chronic conditions. If `null` AEENDTC is treated as "open-ended" (AE continues to present), lab results at any post-AESTDTC date would be associated — potentially creating spurious linkages for unrelated later lab visits.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
`AEENDTC = null` is treated as **open-ended through the data cutoff date**. Lab results dated after `AESTDTC` and before the study data cutoff are considered potentially associated and are flagged `ongoing_ae=True`. A configurable lookforward window (default: 90 days) will cap the association window pending further guidance.

---

## Q4. Ambiguous Compound Verbatims — Single or Dual AE Record?

**Question:**  
When a verbatim like `"N/V"` (nausea/vomiting) is entered, should the system create:  
(a) one AE record with a single preferred clinical term, or  
(b) two separate AE records (one for Nausea, one for Vomiting)?  
Who is authorised to make this clinical call — the data manager, the clinician, or the system?

**Why it matters:**  
Creating dual records requires the service layer to support one-to-many AE expansion from a single verbatim. If the ML layer returns multiple candidates for a compound verbatim, the FastAPI service must know whether to create one or two rows in the AE dataset. This is a schema-level decision affecting `AESEQ` allocation.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
The ML layer will flag compound verbatims as `review_status = AMBIGUOUS` and `is_ambiguous = True`, returning up to 3 candidate terms (`CIL-GI-003`, `CIL-GI-001`, `CIL-GI-002`) with `top_1_term_id = null` without creating records. The human reviewer (clinical data manager) decides how many AE records to create, and the service layer presents all candidates in the review queue interface.

---

## Q5. Confidence Threshold Semantics and Per-SOC Configurability

**Question:**  
What numeric confidence threshold separates `AUTO_CODED` from `REVIEW_REQUIRED`?  
Should the threshold be global (single value across all SOCs) or configurable per SOC?  
Is the threshold value a product decision, a regulatory requirement, or ML-owner discretion?

**Why it matters:**  
The threshold directly determines the auto-coding rate and the human-review workload. A per-SOC threshold is technically feasible but adds complexity to the configuration system and threshold-selection pipeline. The evaluation plan (`services/cil-safety/ml/evaluation/plan.py`) is currently designed around a single global threshold.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
Global threshold of **0.80** (80% model confidence) used for all SOCs. Records with `top_1_confidence >= 0.80` (and not flagged ambiguous/conflicting) receive `AUTO_CODED`; below that, `REVIEW_REQUIRED`. Threshold stored in `services/cil-safety/ml/config/__init__.py` as `AUTO_CODE_THRESHOLD = 0.80` (`review_threshold = 0.60`). Per-SOC thresholds deferred to Day 4+ pending approval.

---

## Q6. Code Confirmation / Override API Contracts

**Question:**  
When a human reviewer overrides an ML-proposed code (e.g. changes `CIL-AE-001 → CIL-AE-007`), what does the override endpoint look like?  
Who owns that endpoint — Tanmay's FastAPI service or the ML layer?  
What data does the ML layer need to receive in a feedback/correction callback (for future fine-tuning)?

**Why it matters:**  
If the ML layer logs overrides for offline evaluation/retraining, Tanmay's service layer (which owns HTTP endpoints, API contracts, and persistence) must agree on the structured correction payload stored in the audit/feedback store.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
All HTTP override endpoints and API contracts are owned by Tanmay's FastAPI service (`/api/v1/ai/cil-safety/...`). When a human reviewer confirms or overrides a code, Tanmay's service persists `{ae_seq, usubjid, original_term_id, corrected_term_id, corrected_by, corrected_at}` in the audit/feedback log for future human-verified offline evaluation. No live model update occurs in Day 2/3.

---

## Q7. Review Queue API Contracts

**Question:**  
How does the ML layer communicate items requiring human review to the review queue service?  
Options:  
  (a) ML layer writes directly to a shared database table  
  (b) ML layer returns `REVIEW_REQUIRED` / `AMBIGUOUS` in the response and the FastAPI service enqueues  
  (c) ML layer calls a separate queue microservice endpoint  

**Why it matters:**  
The queue write path determines where ML ends and service begins. If (a), the ML layer needs database credentials — which conflicts with the service layer owning persistence. If (b), the FastAPI service owns all state transitions. The choice affects the interface contract with Tanmay.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
Option **(b)**: The ML layer returns `review_status = REVIEW_REQUIRED` (or `AMBIGUOUS`) in `AECodingResult`, and normalises/grades lab values via `LabGradeResult`. Tanmay's FastAPI service owns the reconciliation engine, review queue API, and database persistence, and enqueues review/gap items cleanly. The ML layer performs no direct database or queue writes.

---

## Q8. CLINOPS Site-Level Aggregation Restrictions

**Question:**  
Are there data-access restrictions by clinical site when aggregating safety data?  
Specifically:  
- Can site-level lab data be combined across all sites in a single model training run?  
- Are there GCP/ICH E6 or sponsor data-use agreement restrictions limiting cross-site data joins?

**Why it matters:**  
If site-level restrictions apply, synthetic data generation and training pipelines must implement per-site access controls. This affects `services/cil-safety/ml/data_gen/` and the `StudyConfig` model in `services/cil-safety/ml/config/__init__.py`.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
No site-level restrictions assumed for fictional synthetic simulation data. All subjects tagged with `study_id = "RZ-SIM-001"` across `SITE01`–`SITE04` are treated as a single cohort. If real clinical data are ever introduced, site-level partitioning and RBAC scoping will be enforced before any cross-site joins.

---

## Q9. Standard-of-Care Arm Exposure: EXDOSE Field Convention

**Question:**  
For subjects in the Standard of Care (`SoC`) control arm who receive no investigational radiopharmaceutical (`Ac-225`):  
- Should `EXDOSE` be recorded as `null` (empty), `0`, or `"N/A"`?  
- Is `EXDOSE` required to be numeric, and how should `EXDOSU` / `EXDOSE_KBQ_KG` be populated when no investigational drug dose is given?

**Why it matters:**  
The synthetic data generator (`services/cil-safety/ml/data_gen/generator.py`) must produce consistent SDTM-style `EX` domain records without inventing fictional drug doses or regimens for the SoC arm. Downstream validation and service ingestion must agree on whether `EXDOSE` is nullable.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
Standard-of-Care subjects receive `EXTRT = "Standard of Care (Non-Radiopharmaceutical)"`, `EXDOSE = null` (empty in CSV), `EXDOSU = "N/A"`, and `EXDOSE_KBQ_KG = null` in synthetic data — avoiding inventing any unconfirmed drug dose or regimen. This will be revised if SDTM validation requires an explicit numeric placeholder.

---

## Q10. Shared Repository and Contracts Directory Ownership

**Question:**  
Who is the designated owner of `contracts/` at the repository root?  
When will the fixture files in `ml-proposed-contracts/fixtures/` be promoted to official contracts in `contracts/`?  
What approval process is required before ML-proposed interface schemas are treated as frozen API contracts by Tanmay's service layer?

**Why it matters:**  
Currently, ML-proposed fixtures live in `ml-proposed-contracts/` to signal they are not finalized. If Tanmay's service layer starts relying on them before they are approved, schema changes become breaking changes with downstream impact. A clear ownership and promotion process prevents this.

**Provisional safe default [PROVISIONAL — PENDING APPROVAL]:**  
`contracts/` is coordinated under shared service/lead-developer governance (Tanmay owns finalized service API contracts). No file is promoted from `ml-proposed-contracts/fixtures/` to `contracts/` without explicit review and sign-off. All proposed ML interface schemas remain in `ml-proposed-contracts/` and carry `"version": "CIL-ML-v0.1-PROPOSED"` until approved. Tanmay's service may reference proposed fixtures for integration testing only, with the understanding they are provisional and unapproved.

---

*Document generated: Day 2 Sprint (2026-11-25).*

### Day 4 Status Update (2026-11-27)
- **Q1–Q10:** All provisional defaults remain `[PROVISIONAL — PENDING APPROVAL]` pending formal sponsor/lead developer sign-off.
- **Q1 (Creatinine Grading):** Continues to return `CTCAEGrade.PENDING (-2)` with `GradingStatus.PENDING_CLARIFICATION` and is excluded from severe lab numerator/denominator calculations.
- **Q2 & Q4 (Reconciliation Temporal Window & Ambiguity):** Evaluated across 9 explicit scenario cases in `ml-proposed-contracts/fixtures/reconciliation_scenarios.json` (`exact +7d`, `+8d miss`, `wrong_term`, `wrong_usubjid`, `multiple_abnormals`, `ongoing_ae`, `YYYY-MM` partial dates, and unverified `AMBIGUOUS` AEs) while Tanmay owns final production reconciliation rules.
- **Q5 (Auto-Code Threshold):** Day 4 champion `CIL-AE-HYBRID-v0.4-DEMO` carries a development-calibrated operational default threshold of **`0.90`** (`98.00%` precision on `DEV_BENCHMARK_V1`, `97.83%` on secondary filtered-disjoint development holdout `DEV_HOLDOUT_V2`), configurable at runtime pending clinical sign-off.
