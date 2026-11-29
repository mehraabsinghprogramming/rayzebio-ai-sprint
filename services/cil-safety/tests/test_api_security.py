"""Authentication (401) and role permission (403) enforcement for every endpoint."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest

from tests.conftest import TEST_SECRET

SUBJ = "RZ-SIM-001-SITE01-0001"
AE_BODY = {"items": [{"verbatim": "nausea", "ae_seq": "SEC-1", "usubjid": SUBJ}]}
LAB_BODY = {"items": [{"analyte": "PLATELETS", "original_value": 40, "original_unit": "10^9/L", "lln": 150}]}

# (method, path, body)
ENDPOINTS = {
    "ae_code": ("post", "/ae/code", AE_BODY),
    "labs_grade": ("post", "/labs/grade", LAB_BODY),
    "timeline": ("get", f"/subjects/{SUBJ}/timeline", None),
    "summary": ("get", "/summary/ae-by-grade", None),
    "flags": ("get", "/data-quality/flags", None),
    "review_list": ("get", "/review-queue", None),
    "review_confirm": ("post", "/review-queue/999999/confirm", {}),
    "review_override": ("post", "/review-queue/999999/override", {"term_id": "CIL-AE-001", "reason": "test"}),
    "audit": ("get", "/audit-log", None),
}

# Expected: allowed endpoints per role (from the draft permission matrix).
ALLOWED = {
    "SAFETY_PHYSICIAN": set(ENDPOINTS),
    "CLINICAL_SCIENTIST": {"timeline", "summary"},
    "DATA_MANAGER": {"flags", "review_list", "audit"},
    "CLINOPS": {"summary"},
}


def _call(client, api, name, headers):
    method, path, body = ENDPOINTS[name]
    kwargs = {"headers": headers}
    if body is not None:
        kwargs["json"] = body
    return getattr(client, method)(api + path, **kwargs)


def _token(claims, secret=TEST_SECRET):
    return {"Authorization": "Bearer " + jwt.encode(claims, secret, algorithm="HS256")}


def test_health_is_public(client, api):
    r = client.get(api + "/health")
    assert r.status_code == 200 and r.json()["data"]["status"] == "ok"


@pytest.mark.parametrize("name", list(ENDPOINTS))
def test_missing_token_is_401(client, api, name):
    r = _call(client, api, name, {})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHORIZED"
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer not-a-jwt"},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer "},
    ],
    ids=["garbage", "wrong-scheme", "empty"],
)
def test_malformed_token_is_401(client, api, headers):
    assert client.get(api + "/summary/ae-by-grade", headers=headers).status_code == 401


def test_wrong_secret_is_401(client, api):
    exp = datetime.now(timezone.utc) + timedelta(minutes=5)
    h = _token({"sub": "u", "role": "SAFETY_PHYSICIAN", "exp": exp}, secret="some-other-secret-0123456789abcdef")
    assert client.get(api + "/summary/ae-by-grade", headers=h).status_code == 401


def test_expired_token_is_401(client, api):
    exp = datetime.now(timezone.utc) - timedelta(minutes=1)
    r = client.get(api + "/summary/ae-by-grade", headers=_token({"sub": "u", "role": "SAFETY_PHYSICIAN", "exp": exp}))
    assert r.status_code == 401 and r.json()["error"]["message"] == "Token has expired."


def test_missing_role_claim_is_401(client, api):
    exp = datetime.now(timezone.utc) + timedelta(minutes=5)
    assert client.get(api + "/summary/ae-by-grade", headers=_token({"sub": "u", "exp": exp})).status_code == 401


def test_unknown_role_is_403(client, api):
    exp = datetime.now(timezone.utc) + timedelta(minutes=5)
    r = client.get(api + "/summary/ae-by-grade", headers=_token({"sub": "u", "role": "ADMIN", "exp": exp}))
    assert r.status_code == 403


@pytest.mark.parametrize("role", list(ALLOWED))
@pytest.mark.parametrize("name", list(ENDPOINTS))
def test_permission_matrix(client, api, auth, role, name):
    r = _call(client, api, name, auth(role))
    if name in ALLOWED[role]:
        assert r.status_code not in (401, 403), r.json()
    else:
        assert r.status_code == 403, f"{role} should be denied {name}"
        assert r.json()["error"]["code"] == "FORBIDDEN"


def test_clinops_cannot_filter_by_term(client, api, auth):
    r = client.get(api + "/summary/ae-by-grade?term=Nausea", headers=auth("CLINOPS"))
    assert r.status_code == 403


def test_clinops_sees_site_counts_only(client, api, auth):
    data = client.get(api + "/summary/ae-by-grade", headers=auth("CLINOPS")).json()["data"]
    assert data["view"] == "site_counts"
    for item in data["items"]:
        assert set(item) == {"site", "grade_1", "grade_2", "grade_3", "grade_4", "total", "subjects_with_ae"}
