# CIL Safety Service — design and permission notes

Author: Tanmay (Service Owner) · Date: 2026-11-28 · Contract: v0.1.1 (proposed)

## 1. Objective and actors

Help a **safety physician** standardise investigator AE verbatims, grade lab toxicity
and find **potentially missing AE reports** in the fictional study RZ-SIM-001.
Actors: SAFETY_PHYSICIAN (decides), CLINICAL_SCIENTIST (subject-level read),
DATA_MANAGER (data quality and review queue), CLINOPS (site counts only).
Decision support only: every potential gap and low-confidence code goes to a human.

## 2. Architecture

- **One FastAPI service**, ML imported in-process via `app/ml_gateway.py` (no HTTP hop,
  no duplicated ML logic). Mehraab's `CILSafetyMLService` validates and runs AE coding
  and lab grading; the service owns everything around it.
- **SQLite** (proposed; confirm with platform devs). On first start the service loads
  `dm/ex/ae/lb` CSVs, codes all 611 AEs (≈0.6 s), grades 2,400 labs, reconciles, and
  builds flags. Derived tables (`reconciliation_results`, `data_quality_flags`) are
  recomputed after every coding change or physician decision, so they never go stale.
- **Ground truth is never read by the service.** The Docker image deletes it at build.

Alternatives considered: SQLAlchemy/Postgres (heavier, unnecessary for a single-file
demo DB; `sqlite3` keeps dependencies small); separate ML microservice (adds a network
hop and a second container for no benefit in this sprint).

## 3. Reconciliation rules

For every lab the ML grader marks eligible (CTCAE grade ≥ 3), look for an AE **for the
same subject** coded to the lab's expected term (`ANALYTE_AE_MAPPING`, e.g. platelets →
CIL-AE-001 Thrombocytopenia) whose interval `[AESTDTC − 7d, AEENDTC + 7d]` contains the
lab date. Boundaries are inclusive (±7 matches, ±8 does not).

| Status | Meaning | Flag |
|---|---|---|
| `MATCHED` | coded AE certainly overlaps | – |
| `UNRECONCILED_GAP` | no AE can overlap → potential missing AE | `RECONCILIATION_GAP` (HIGH) |
| `INDETERMINATE_PARTIAL_DATE` | overlap depends on a missing day/month | `RECONCILIATION_INDETERMINATE` |
| `PENDING_AE_CONFIRMATION` | only an AE awaiting coding review could match | `RECONCILIATION_PENDING_AE_CODE` |
| `EXCLUDED_PENDING_CLARIFICATION` | grade PENDING (creatinine, no thresholds) | – |
| `EXCLUDED_UNRESOLVED` | ungradable (unsupported unit / bad LLN) | `LAB_UNGRADABLE` |

Decisions:
- **Partial dates are never imputed.** `YYYY-MM` becomes the range of days it could be.
  "Certain" = true for every day in the range; "possible" = true for some day.
- **Ongoing AEs** (empty `AEENDTC`) are open-ended: present from start onward.
- **Effective AE code** = physician decision, else auto-code above the model threshold.
  An unconfirmed code blocks a gap only if the target term is among its candidates
  (or candidates are unknown) → `PENDING_AE_CONFIRMATION`, never a silent match.
- A physician confirm/override re-runs reconciliation and returns the status changes.

### Measured (seed 42, all 45 severe labs, Mehraab's independent scorer)

Reproduce with `scripts/evaluate_reconciliation.py` (writes `docs/reconciliation-evaluation.json`);
full write-up with failure examples in `docs/evaluation-report.md` §9.

Run on 2026-11-28 with `CIL-AE-HYBRID-v0.4-DEMO`:

| Scoring mode | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| Strict (only `UNRECONCILED_GAP` = gap) | 15 | 0 | 0 | 30 | 1.000 | 1.000 |
| Review (anything not `MATCHED` = flagged) | 15 | 3 | 0 | 27 | 0.833 | 1.000 |

The 3 review-mode false positives are labs whose matching AE is still in the coding
review queue; confirming those codes turns them `MATCHED`. Status counts: 27 matched,
15 gaps, 3 pending AE confirmation, 480 creatinine excluded. Shared edge-case scenarios
(`reconciliation_scenarios.json`): **9/9 pass**.

Caveat: the planted gaps come from the same generator, so this shows the engine is
correct on the synthetic design, not that it generalises to real data.

## 4. Timeline and summaries

- Study day: Day 1 = first dose (`min(EXSTDTC)`, fallback `RFSTDTC`), no Day 0.
  Partial dates return `study_day: null` plus `study_day_range`.
- AE-by-grade uses the **investigator grade** (`AETOXGR`) and the effective code.
  AEs still in review are counted under "Pending coding review" instead of being
  dropped or guessed.

## 5. Security, audit, logging

- JWT HS256 (`sub`, `role`, `exp` required). 401 vs 403 as per the brief.
- Permission matrix: `contracts/cil-safety/permission-matrix.md`.
- Audit: append-only table (DB triggers block UPDATE/DELETE). Actions: `DATA_LOADED`,
  `AE_CODED`, `AE_CODE_CONFIRMED`, `AE_CODE_OVERRIDDEN`, and `RECONCILIATION_STATUS_CHANGED`
  (one entry per lab whose derived status a request changed), each with actor, role,
  UTC timestamp, request id, old value, new value, reason. Values are codes and
  statuses, not verbatim text.
- A model re-run never overwrites a physician decision.
- Logs: JSON lines, route template instead of raw path, allow-listed fields only,
  validation errors never echo submitted input.

## 6. Known limitations / next week

- Review-queue/audit paths, health access, CLINOPS aggregation and error codes need approval.
- `/labs/grade` is stateless (ad-hoc grading isn't stored); study labs are graded on load.
- Reconciliation reruns fully on each decision (fine at 2,400 labs; per-subject refresh later).
- Creatinine excluded until thresholds are approved (Q1).
- No rate limiting or token revocation; dev secret only.
- Compose ports/service names for Teams A/C are placeholders.
