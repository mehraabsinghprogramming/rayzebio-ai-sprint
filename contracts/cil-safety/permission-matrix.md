# Permission matrix — DRAFT (pending approval)

Enforced in `services/cil-safety/app/security/rbac.py` at the API dependency layer and,
for CLINOPS summaries, in the SQL query itself (term-level rows are never selected).
Verified by `tests/test_api_security.py::test_permission_matrix` (every role × endpoint).

| Endpoint | SAFETY_PHYSICIAN | CLINICAL_SCIENTIST | DATA_MANAGER | CLINOPS |
|---|---|---|---|---|
| `GET /health` | public | public | public | public |
| `POST /ae/code` | Allow | Deny* | Deny* | Deny |
| `POST /labs/grade` | Allow | Deny* | Deny* | Deny |
| `GET /subjects/{usubjid}/timeline` | Allow | Allow | Deny* | Deny |
| `GET /summary/ae-by-grade` | Allow (full) | Allow (full)* | Deny* | Site counts only (term filter → 403) |
| `GET /data-quality/flags` | Allow | Deny* | Allow | Deny |
| `GET /review-queue`, `/review-queue/{id}` | Allow | Deny* | Allow (read) | Deny |
| `POST /review-queue/{id}/confirm`, `/override` | Allow | Deny | Deny | Deny |
| `GET /audit-log` | Allow | Deny | Allow* | Deny |

`*` = Team B proposal from the playbook, not yet approved.

Responses: no/invalid/expired token → **401** (`WWW-Authenticate: Bearer`); valid token
with a role lacking permission (or an unrecognised role) → **403**.

JWT (HS256, dev secret in `.env.example`): required claims `sub`, `role`, `exp`;
`iss` enforced only when `JWT_ISSUER` is set.
