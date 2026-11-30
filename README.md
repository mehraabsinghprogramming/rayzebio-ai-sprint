# RayzeBio AI/ML Sprint — Team B: CIL (Clinical Intelligence Layer)

Safety-intelligence service for the **fictional** radiopharmaceutical study `RZ-SIM-001`.
It codes investigator-written adverse events (AEs) to preferred terms, grades lab
toxicity (simplified CTCAE v5.0), and flags severe labs with no matching AE, so a
safety physician can see each subject's safety picture in one place.

> Decision-support prototype on **synthetic data only**. Not RYZ101/ACTION-1 data,
> not a clinical diagnosis tool, not a medical device, not MedDRA.

Team B: Mehraab Singh (lead, ML owner) · Tanmay Kataria (service owner).

## Quick start (one command)

```bash
cp .env.example .env            # optional; defaults are the dev values
docker compose up --build cil-safety
```

- Swagger UI: <http://localhost:8001/docs>. Click **Authorize** and paste a token (see below).
- Health: `curl -s localhost:8001/api/v1/ai/cil-safety/health`

The image regenerates the seeded study (seed 42) at build time and loads it on startup.

## Local development (Python 3.11)

```bash
uv python install 3.11 && uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt -r services/cil-safety/requirements-service.txt

cd services/cil-safety
../../.venv/bin/python scripts/seed.py --reset            # generate data (seed 42) + build DB
../../.venv/bin/uvicorn app.main:app --port 8000          # http://localhost:8000/docs
../../.venv/bin/python scripts/make_dev_token.py SAFETY_PHYSICIAN --user dr-demo
```

Roles for tokens: `SAFETY_PHYSICIAN`, `CLINICAL_SCIENTIST`, `DATA_MANAGER`, `CLINOPS`.

## Tests

```bash
(cd services/cil-safety && ../../.venv/bin/python scripts/seed.py --reset)   # once: generates data/synthetic
.venv/bin/python -m pytest -q                              # ML + service suites (228 tests)
.venv/bin/python -m pytest services/cil-safety/tests -q    # service only; needs no seeding
```

Two ML tests check the on-disk generated files, so run the seed step first on a fresh
clone (verified on a clean checkout: 228 passed after seeding).

## Example requests

```bash
B=http://localhost:8001/api/v1/ai/cil-safety
T=$(cd services/cil-safety && ../../.venv/bin/python scripts/make_dev_token.py SAFETY_PHYSICIAN)

# AE coding (batch): misspelling, abbreviation, ambiguous compound term
curl -s -X POST $B/ae/code -H "Authorization: Bearer $T" -H 'Content-Type: application/json' -d '{"items":[
  {"verbatim":"thrombocytopaenia","ae_seq":"X1","usubjid":"RZ-SIM-001-SITE01-0001"},
  {"verbatim":"N/V","ae_seq":"X2","usubjid":"RZ-SIM-001-SITE01-0001"}]}'

# Lab grading (batch, mixed units)
curl -s -X POST $B/labs/grade -H "Authorization: Bearer $T" -H 'Content-Type: application/json' \
  -d '{"items":[{"analyte":"PLATELETS","original_value":45000,"original_unit":"/µL","lln":150000}]}'

# Subject timeline, summary, potential missing AEs
curl -s $B/subjects/RZ-SIM-001-SITE01-0001/timeline -H "Authorization: Bearer $T"
curl -s "$B/summary/ae-by-grade?arm=Standard%20of%20Care&site=SITE02" -H "Authorization: Bearer $T"
curl -s "$B/data-quality/flags?flag_type=RECONCILIATION_GAP" -H "Authorization: Bearer $T"
```

Full demo sequence: `BASE=http://localhost:8001 services/cil-safety/scripts/demo.sh`.

## API (base `/api/v1/ai/cil-safety`)

`GET /health` · `POST /ae/code` · `POST /labs/grade` · `GET /subjects/{usubjid}/timeline` ·
`GET /summary/ae-by-grade` · `GET /data-quality/flags` · review queue
(`GET /review-queue`, `POST /review-queue/{id}/confirm|override`) · `GET /audit-log`.
Shared envelope `{success, data, error, meta{request_id, model_version, latency_ms}}`;
401 missing/bad token, 403 wrong role, 422 invalid input.

## Results (seed 42, measured 30 Nov 2026)

| Measure | Target | Result | Source |
|---|---|---|---|
| AE top-1 / top-3, 300 hand-labelled verbatims | ≥0.85 / ≥0.95 | **Not yet measured**: locked human test set has 0 annotations. Development holdout: 0.70 / 0.83 | `docs/evaluation-report.md` §1–3 |
| Lab grading, hand-built boundary/unit cases | 100% | 56/56 | `docs/evaluation-report.md` §6 |
| Low-confidence terms auto-coded | 0 | 0 (enforced by gate; tested) | `services/cil-safety/tests/test_api_contract.py` |
| Reconciliation vs planted gaps | report P/R | precision 1.000, recall 1.000 (strict); 9/9 scenarios | `docs/evaluation-report.md` §9 |
| Generator reproducible from seed | yes | yes | `services/cil-safety/ml/tests/test_clinical_data_generator.py` |

## Repository map

| Path | What | Owner |
|---|---|---|
| `services/cil-safety/app/` | FastAPI service: API, persistence, reconciliation, timeline, RBAC, audit | Tanmay |
| `services/cil-safety/ml/` | Generator, dictionary, AE coder, lab grading, evaluation | Mehraab |
| `services/cil-safety/tests/`, `ml/tests/` | Service tests / ML tests | Tanmay / Mehraab |
| `contracts/cil-safety/` | OpenAPI, JSON schemas, fixtures, permission matrix (proposed v0.1.1) | Tanmay |
| `docs/design_note.md`, `docs/service-notes.md` | Design: ML and service | Mehraab / Tanmay |
| `docs/evaluation-report.md`, `docs/model-card.md` | Evaluation report, model card | Mehraab (+ §9 Tanmay) |
| `docker-compose.yml`, `services/cil-safety/Dockerfile` | One-command startup | Tanmay |
| `docs/handoff.md` | Dated handoff log | both |

## Known limitations and next week

- AE accuracy targets are unverified until ≥300 human-labelled verbatims exist; the development holdout (70% top-1) is below the 0.85 target.
- Creatinine is ungraded (no thresholds supplied); Haemoglobin grade 4 is not graded.
- Review-queue and audit paths, `/health` access, and proposed RBAC entries still need lead approval.
- SQLite single-file persistence; dev JWT secret; no rate limiting or token revocation.
- Next week: collect the locked human test set, per-subject incremental reconciliation, Postgres, integration with Teams A/C in shared Compose.

Details: `services/cil-safety/README.md` (service runbook) and `services/cil-safety/README_ML.md` (ML setup).
