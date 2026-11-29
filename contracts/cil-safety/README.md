# CIL Safety API contract — v0.1.1 (PROPOSED)

> **Status: PROPOSED, pending written approval from the platform lead and Team A
> (shared contracts owner).** Committed after the 25 Nov freeze target; any change
> after approval needs a written note, lead agreement and a version bump.

Owner: Tanmay (Team B Service Owner). Base path: `/api/v1/ai/cil-safety`.

| File | Contents |
|---|---|
| `openapi.json` | Generated from the running FastAPI app (`scripts/export_contracts.py`). A test fails if it goes stale. |
| `schemas/*.schema.json` | JSON Schemas for request bodies. |
| `fixtures/*.json` | Real request/response pairs captured from the service on the seeded synthetic study (latency and timestamps vary per run). |
| `permission-matrix.md` | Role → endpoint access as enforced in code. |

## Shared envelope

```json
{"success": true, "data": {}, "error": null,
 "meta": {"request_id": "…", "model_version": "CIL-AE-HYBRID-v0.4-DEMO", "latency_ms": 12.3}}
```

Errors: `{"success": false, "data": null, "error": {"code", "message", "details": []}, "meta": {…}}`.
`X-Request-ID` is accepted (pattern `[A-Za-z0-9._:-]{1,128}`) or generated, and echoed in
the response header and `meta.request_id`. `meta.model_version` is the AE model for
coding/default endpoints and the lab rule version for `/labs/grade`.

## Items needing approval

1. Review-queue, confirm/override and audit-log **paths** (brief leaves them unspecified).
2. `/health` is unauthenticated.
3. Proposed matrix entries (`*` in `permission-matrix.md`).
4. Error codes beyond 401/403/422.
5. Reconciliation status vocabulary (see `docs/service-notes.md`).

## Changelog

| Version | Date | Change | Breaking? |
|---|---|---|---|
| 0.1.0 | 2026-11-28 | Initial proposed contract (5 endpoints + health, review queue, audit log). | – |
| 0.1.1 | 2026-11-30 | OpenAPI now declares the `BearerJWT` HTTP bearer scheme on every protected route (Swagger "Authorize"). New audit action `RECONCILIATION_STATUS_CHANGED`. No path, field or status-code changes. | No |
