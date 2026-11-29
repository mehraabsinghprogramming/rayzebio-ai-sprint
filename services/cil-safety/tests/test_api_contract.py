"""Envelope, request-ID, validation (422), pagination and endpoint behaviour."""

from __future__ import annotations

import pytest

SUBJ = "RZ-SIM-001-SITE01-0001"


def _assert_envelope(body, success):
    assert set(body) == {"success", "data", "error", "meta"}
    assert body["success"] is success
    assert set(body["meta"]) == {"request_id", "model_version", "latency_ms"}
    assert body["meta"]["latency_ms"] >= 0
    if success:
        assert body["error"] is None and body["data"] is not None
    else:
        assert body["data"] is None
        assert {"code", "message", "details"} <= set(body["error"])
        assert "Traceback" not in str(body)


def test_request_id_echoed_in_header_and_meta(client, api):
    r = client.get(api + "/health", headers={"X-Request-ID": "demo-req-123"})
    assert r.headers["x-request-id"] == "demo-req-123"
    assert r.json()["meta"]["request_id"] == "demo-req-123"


def test_unsafe_request_id_is_replaced(client, api):
    r = client.get(api + "/health", headers={"X-Request-ID": "bad id with spaces <script>"})
    assert r.headers["x-request-id"] != "bad id with spaces <script>"
    assert r.json()["meta"]["request_id"] == r.headers["x-request-id"]


def test_errors_use_envelope(client, api, auth):
    _assert_envelope(client.get(api + "/nope").json(), False)
    _assert_envelope(client.get(api + "/summary/ae-by-grade").json(), False)
    _assert_envelope(client.get(api + "/data-quality/flags", headers=auth("CLINOPS")).json(), False)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"items": []},
        {"items": [{"verbatim": "", "ae_seq": "1", "usubjid": SUBJ}]},
        {"items": [{"verbatim": "x" * 1001, "ae_seq": "1", "usubjid": SUBJ}]},
        {"items": [{"verbatim": "nausea", "ae_seq": "1"}]},
        {"items": [{"verbatim": "nausea", "ae_seq": "1", "usubjid": SUBJ, "extra": 1}]},
        {"items": [{"verbatim": "nausea", "ae_seq": str(i), "usubjid": SUBJ} for i in range(101)]},
    ],
    ids=["no-items", "empty", "blank-verbatim", "too-long", "missing-field", "extra-field", "batch-over-100"],
)
def test_ae_code_validation_422(client, api, auth, body):
    r = client.post(api + "/ae/code", json=body, headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 422
    _assert_envelope(r.json(), False)


def test_validation_errors_do_not_echo_input(client, api, auth):
    secret_text = "patient said something private " * 40
    r = client.post(api + "/ae/code", json={"items": [{"verbatim": secret_text, "ae_seq": "1", "usubjid": SUBJ}]},
                    headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 422 and "patient said" not in r.text


def test_whitespace_verbatim_rejected_by_ml_validation(client, api, auth):
    r = client.post(api + "/ae/code", json={"items": [{"verbatim": "   ", "ae_seq": "1", "usubjid": SUBJ}]},
                    headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 422


def test_ae_code_returns_ranked_candidates(client, api, auth):
    r = client.post(api + "/ae/code", headers=auth("SAFETY_PHYSICIAN"), json={"items": [
        {"verbatim": "thrombocytopaenia", "ae_seq": "C-1", "usubjid": SUBJ},
        {"verbatim": "N/V", "ae_seq": "C-2", "usubjid": SUBJ},
    ]})
    assert r.status_code == 200
    body = r.json()
    _assert_envelope(body, True)
    assert body["meta"]["model_version"].startswith("CIL-AE-")
    first, ambiguous = body["data"]["results"]
    assert 1 <= len(first["top_candidates"]) <= 3
    assert first["review_status"] in {"AUTO_CODED", "REVIEW_REQUIRED", "AMBIGUOUS", "CONFLICT"}
    # Ambiguous compound verbatim must never be silently auto-coded.
    assert ambiguous["review_status"] != "AUTO_CODED"
    assert ambiguous["review_queue_id"] is not None


def test_low_confidence_never_auto_coded(client, api, auth, ml_gateway):
    r = client.post(api + "/ae/code", headers=auth("SAFETY_PHYSICIAN"), json={"items": [
        {"verbatim": v, "ae_seq": f"LC-{i}", "usubjid": SUBJ}
        for i, v in enumerate(["felt off", "zzzz qqq", "low plts", "rash?", "tired n sick"])
    ]})
    for res in r.json()["data"]["results"]:
        if res["top_1_confidence"] < ml_gateway.auto_code_threshold:
            assert res["review_status"] != "AUTO_CODED"


@pytest.mark.parametrize(
    "item,grade",
    [
        ({"analyte": "PLATELETS", "original_value": 45000, "original_unit": "/µL", "lln": 150000}, 3),
        ({"analyte": "PLATELETS", "original_value": 24.9, "original_unit": "10^9/L", "lln": 150}, 4),
        ({"analyte": "NEUTROPHILS", "original_value": 0.9, "original_unit": "10^3/µL", "lln": 1.8}, 3),
        ({"analyte": "HAEMOGLOBIN", "original_value": 75, "original_unit": "g/L", "lln": 120}, 3),
        ({"analyte": "CREATININE", "original_value": 300, "original_unit": "µmol/L"}, -2),
        ({"analyte": "PLATELETS", "original_value": 40, "original_unit": "furlongs", "lln": 150}, -1),
    ],
    ids=["mixed-unit-g3", "g4", "neutrophil-g3", "hb-gL-g3", "creatinine-pending", "unsupported-unit"],
)
def test_labs_grade(client, api, auth, item, grade):
    r = client.post(api + "/labs/grade", json={"items": [item]}, headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 200
    assert r.json()["data"]["results"][0]["grade"] == grade
    assert r.json()["meta"]["model_version"].startswith("CIL-CTCAE")


def test_labs_grade_invalid_item_reports_index(client, api, auth):
    items = [{"analyte": "PLATELETS", "original_value": 100, "original_unit": "10^9/L", "lln": 150},
             {"analyte": "UNOBTAINIUM", "original_value": 1, "original_unit": "10^9/L"}]
    r = client.post(api + "/labs/grade", json={"items": items}, headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 422 and "items[1]" in r.json()["error"]["message"]


def test_timeline_ordered_with_study_days(client, api, auth):
    r = client.get(api + f"/subjects/{SUBJ}/timeline", headers=auth("CLINICAL_SCIENTIST"))
    data = r.json()["data"]
    assert r.status_code == 200 and data["first_dose_date"]
    first_dose = next(e for e in data["events"] if e["type"] == "DOSE" and e["cycle"] == 1)
    assert first_dose["study_day"] == 1
    days = [e["study_day"] for e in data["events"] if e["study_day"] is not None]
    assert 0 not in days
    sortable = [e["date"][:10] for e in data["events"] if e["date_precision"] == "day"]
    assert sortable == sorted(sortable)
    assert {e["type"] for e in data["events"]} == {"DOSE", "AE", "LAB"}


def test_timeline_partial_date_has_range_not_day(client, api, auth, settings):
    import sqlite3
    conn = sqlite3.connect(settings.database_path)
    subj = conn.execute("SELECT usubjid FROM lab_results WHERE is_partial_date=1 LIMIT 1").fetchone()[0]
    conn.close()
    events = client.get(api + f"/subjects/{subj}/timeline", headers=auth("SAFETY_PHYSICIAN")).json()["data"]["events"]
    partial = [e for e in events if e["date_precision"] == "month"]
    assert partial and all(e["study_day"] is None and len(e["study_day_range"]) == 2 for e in partial)


def test_timeline_unknown_subject_404(client, api, auth):
    r = client.get(api + "/subjects/RZ-NOPE/timeline", headers=auth("SAFETY_PHYSICIAN"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "SUBJECT_NOT_FOUND"


def test_summary_filters(client, api, auth):
    h = auth("SAFETY_PHYSICIAN")
    full = client.get(api + "/summary/ae-by-grade?page_size=100", headers=h).json()["data"]
    arm = client.get(api + "/summary/ae-by-grade?arm=standard of care&page_size=100", headers=h).json()["data"]
    site = client.get(api + "/summary/ae-by-grade?site=SITE02", headers=h).json()["data"]
    term = client.get(api + "/summary/ae-by-grade?term=Thrombocytopenia", headers=h).json()["data"]
    assert 0 < arm["totals"]["total"] < full["totals"]["total"]
    assert 0 < site["totals"]["total"] < full["totals"]["total"]
    assert term["total"] == 1 and term["items"][0]["term_id"] == "CIL-AE-001"
    assert sum(full["totals"][f"grade_{g}"] for g in (1, 2, 3, 4)) == full["totals"]["total"]


@pytest.mark.parametrize("q", ["arm=placebo", "site=SITE99", "term=not-a-term", "sort=bogus"])
def test_summary_bad_filters_422(client, api, auth, q):
    assert client.get(api + f"/summary/ae-by-grade?{q}", headers=auth("SAFETY_PHYSICIAN")).status_code == 422


def test_flags_pagination_and_filters(client, api, auth):
    h = auth("DATA_MANAGER")
    p1 = client.get(api + "/data-quality/flags?page=1&page_size=10", headers=h).json()["data"]
    p2 = client.get(api + "/data-quality/flags?page=2&page_size=10", headers=h).json()["data"]
    assert len(p1["items"]) == 10 and p1["total"] > 10
    assert not {i["flag_id"] for i in p1["items"]} & {i["flag_id"] for i in p2["items"]}
    assert p1["items"][0]["severity"] == "HIGH"  # default sort: most severe first
    gaps = client.get(api + "/data-quality/flags?flag_type=RECONCILIATION_GAP&page_size=100", headers=h).json()["data"]
    assert gaps["total"] == 15 and all(i["flag_type"] == "RECONCILIATION_GAP" for i in gaps["items"])


@pytest.mark.parametrize("q", ["page=0", "page_size=0", "page_size=101", "severity=CRITICAL", "sort=-nope"])
def test_flags_bad_params_422(client, api, auth, q):
    r = client.get(api + f"/data-quality/flags?{q}", headers=auth("DATA_MANAGER"))
    assert r.status_code == 422
    _assert_envelope(r.json(), False)


def test_committed_openapi_matches_code():
    """Fails if routes/schemas changed without re-running scripts/export_contracts.py."""
    import json

    from app.config import REPO_ROOT
    from scripts.export_contracts import build_openapi

    committed = json.loads((REPO_ROOT / "contracts" / "cil-safety" / "openapi.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(build_openapi(), sort_keys=True)), \
        "contracts/cil-safety/openapi.json is stale: run scripts/export_contracts.py"


def test_openapi_declares_bearer_auth_for_swagger(client):
    spec = client.get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["BearerJWT"] == {
        "type": "http", "scheme": "bearer",
        "description": "HS256 JWT with claims sub, role, exp. Mint one with scripts/make_dev_token.py."}
    timeline = next(v for k, v in spec["paths"].items() if k.endswith("/timeline"))["get"]
    assert {"BearerJWT": []} in timeline["security"]
    health = next(v for k, v in spec["paths"].items() if k.endswith("/health"))["get"]
    assert "security" not in health
