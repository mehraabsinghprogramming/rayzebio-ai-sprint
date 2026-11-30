# CIL Safety Service — runbook

FastAPI service for the Team B clinical safety intelligence prototype (fictional study
`RZ-SIM-001`). It wraps Mehraab's ML package (`ml/`) in-process and adds the API,
persistence, reconciliation, timelines, summaries, review workflow, JWT/RBAC, audit
and Docker. **Decision support only — not a diagnosis tool or medical device. All data
is synthetic.**

Owner: Tanmay (Service Owner). ML package: Mehraab (see `README_ML.md`).

## Layout

```
services/cil-safety/
├── app/
│   ├── main.py                 # app factory, error handlers, startup data load
│   ├── config.py               # env-driven settings
│   ├── ml_gateway.py           # the only place the service calls ml.*
│   ├── api/                    # envelope, deps (auth/RBAC/pagination), schemas, routers
│   ├── database/               # SQLite schema, connection, CSV loader + derived refresh
│   ├── reconciliation/         # partial-date ranges + lab↔AE matching engine
│   ├── timeline/               # subject timeline builder
│   ├── review/                 # review queue confirm/override workflow
│   ├── security/               # JWT validation, permission matrix
│   ├── audit/                  # append-only audit writer
│   └── middleware/             # X-Request-ID, latency, structured access log
├── tests/                      # API, security, workflow, reconciliation tests
├── scripts/                    # seed.py, make_dev_token.py, evaluate_reconciliation.py,
│                               # export_contracts.py, demo.sh
├── Dockerfile
└── requirements-service.txt
```

## Local setup (Python 3.11)

```bash
uv python install 3.11
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt -r services/cil-safety/requirements-service.txt
# seed: generate the study (seed 42, gitignored) and build the DB in one step
cd services/cil-safety && ../../.venv/bin/python scripts/seed.py --reset && cd ../..
```

`scripts/seed.py` options: `--seed N`, `--reset` (wipe DB; use before each demo rehearsal),
`--skip-generate` (reuse existing CSVs), `--data-dir PATH`.

Run from the repository root unless noted.

## Run

```bash
cd services/cil-safety
../../.venv/bin/uvicorn app.main:app --reload --port 8000
```

On first start the service loads `data/synthetic/*.csv` (falling back to the 8-row
`data/fixtures/sample_*.csv`), codes all AEs, grades all labs, runs reconciliation
and builds data-quality flags into `services/cil-safety/var/cil_safety.db`. Delete that
file to reload from scratch.

Swagger UI: <http://localhost:8000/docs> → **Authorize** (lock icon, `BearerJWT`) → paste a token
(the raw token, without the word `Bearer`):

```bash
cd services/cil-safety
../../.venv/bin/python scripts/make_dev_token.py SAFETY_PHYSICIAN --user dr-demo
```

## Docker

```bash
docker compose up --build cil-safety
curl -s localhost:8001/api/v1/ai/cil-safety/health
```

The image regenerates the seeded study at build time and deletes the planted ground
truth, so the container only sees runtime inputs. The SQLite file lives in the
`cil-safety-db` volume (`docker compose down -v` to reset).

## Test

```bash
.venv/bin/python -m pytest services/cil-safety/tests -q          # service suite
.venv/bin/python -m pytest -q                                     # ML + service
```

Tests generate their own seeded dataset in a temp dir and use a fresh DB per module;
`tests/test_fixture_e2e.py` runs the whole flow on the tracked 8-row `data/fixtures/` only.

## Pre-demo live verification

```bash
docker compose down -v && docker compose up -d --build cil-safety
.venv/bin/python services/cil-safety/scripts/verify_live.py      # 102 black-box checks, exit 1 on failure
docker compose down -v && docker compose up -d cil-safety        # reset before the real demo
```

Covers health/OpenAPI/envelope, every 401 case, all 40 role × endpoint cells, AE coding
(including 0 low-confidence auto-codes), 60+ lab boundary/unit cases against an independent
re-implementation of the CTCAE table, timelines, summary filters, flag paging, an
independent gap oracle (ground-truth labels + ±7 days), review/override/409, audit
contents, DB-level append-only, and log privacy. It mutates the DB, hence the reset.

## Evaluate reconciliation

```bash
cd services/cil-safety && ../../.venv/bin/python scripts/evaluate_reconciliation.py --seed 42
```

Regenerates the study in a temp dir, loads it through the real service path, scores every
severe lab against the planted gaps with Mehraab's independent scorer, runs the 9 shared
scenarios and writes `docs/reconciliation-evaluation.json` (results: `docs/evaluation-report.md` §9).

## API (base `/api/v1/ai/cil-safety`)

| Method | Path | Roles | Notes |
|---|---|---|---|
| GET | `/health` | public (pending approval) | DB + model status |
| POST | `/ae/code` | PHYSICIAN | batch ≤100; persists; low-confidence → review queue |
| POST | `/labs/grade` | PHYSICIAN | batch ≤100; stateless |
| GET | `/subjects/{usubjid}/timeline` | PHYSICIAN, SCIENTIST | doses, AEs, labs; Day 1 = first dose |
| GET | `/summary/ae-by-grade` | PHYSICIAN, SCIENTIST (full); CLINOPS (site counts) | `arm`, `site`, `term`, `sort`, paging |
| GET | `/data-quality/flags` | PHYSICIAN, DATA_MANAGER | `flag_type`, `severity`, `site`, `usubjid`, `sort`, paging |
| GET | `/review-queue` | PHYSICIAN, DATA_MANAGER | **proposed path** |
| GET | `/review-queue/{id}` | PHYSICIAN, DATA_MANAGER | **proposed path** |
| POST | `/review-queue/{id}/confirm` | PHYSICIAN | **proposed path**; accepts model top-1 |
| POST | `/review-queue/{id}/override` | PHYSICIAN | **proposed path**; `term_id` + `reason` required |
| GET | `/audit-log` | PHYSICIAN, DATA_MANAGER | **proposed path**; read-only |

Every response: `{"success", "data", "error", "meta": {"request_id", "model_version", "latency_ms"}}`.
Audit actions: `DATA_LOADED`, `AE_CODED`, `AE_CODE_CONFIRMED`, `AE_CODE_OVERRIDDEN`,
`RECONCILIATION_STATUS_CHANGED` (one per lab whose status a decision changed).
Errors: `401 UNAUTHORIZED`, `403 FORBIDDEN`, `404 *_NOT_FOUND`, `409 REVIEW_ITEM_ALREADY_RESOLVED`,
`422 VALIDATION_ERROR | UNKNOWN_TERM | CONFIRM_REQUIRES_TERM`, `500 INTERNAL_ERROR`. No stack traces.
Lists: `page` (≥1), `page_size` (1–100), `sort=field` / `sort=-field`.

Full schema: `contracts/cil-safety/openapi.json`; real examples: `contracts/cil-safety/fixtures/`.
Regenerate both after API changes: `cd services/cil-safety && ../../.venv/bin/python scripts/export_contracts.py`.

## Example requests

```bash
TOKEN=$(cd services/cil-safety && ../../.venv/bin/python scripts/make_dev_token.py SAFETY_PHYSICIAN)
B=http://localhost:8000/api/v1/ai/cil-safety

curl -s -X POST $B/ae/code -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"items":[{"verbatim":"low plts","ae_seq":"D1","usubjid":"RZ-SIM-001-SITE01-0001"}]}'

curl -s -X POST $B/labs/grade -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"items":[{"analyte":"PLATELETS","original_value":45000,"original_unit":"/µL","lln":150000}]}'

curl -s "$B/data-quality/flags?flag_type=RECONCILIATION_GAP" -H "Authorization: Bearer $TOKEN"
```

`scripts/demo.sh` runs the full demo sequence (misspelled AE, ambiguous AE review,
mixed-unit lab, missing-AE flag, timeline, physician override, forbidden role).

## Logging

JSON lines on stdout, one access line per request with `request_id`, method, the
**route template** (not the raw path), status, latency and caller role. No subject IDs,
request bodies or clinical free text are logged; uvicorn's raw access log is disabled.
