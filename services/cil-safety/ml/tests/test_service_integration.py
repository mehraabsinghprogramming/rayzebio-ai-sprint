"""
End-to-end contract and local WSGI integration tests for :mod:`ml.integration`.

Author: Mehraab Singh (ML Owner)
"""

from __future__ import annotations

import io
import json
from wsgiref.util import setup_testing_defaults

from ml.ae_coding import HYBRID_MODEL_VERSION, ReviewStatus, ServiceEnvelope
from ml.integration import CILSafetyMLService, create_ml_preview_wsgi_app
from ml.lab import CTCAEGrade, GradingStatus, LAB_RULE_VERSION


def _invoke_wsgi(
    app,
    method: str,
    path: str,
    body_obj=None,
    *,
    raw_bytes: bytes | None = None,
    request_id: str = "test-req-001",
) -> tuple[int, dict]:
    environ: dict = {}
    setup_testing_defaults(environ)
    environ["REQUEST_METHOD"] = method
    environ["PATH_INFO"] = path
    environ["HTTP_X_REQUEST_ID"] = request_id
    if raw_bytes is not None:
        raw = raw_bytes
    elif body_obj is not None:
        raw = json.dumps(body_obj).encode("utf-8")
    else:
        raw = b""
    environ["wsgi.input"] = io.BytesIO(raw)
    environ["CONTENT_LENGTH"] = str(len(raw))

    captured: list[tuple[str, list[tuple[str, str]]]] = []

    def _start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured.append((status, headers))

    chunks = b"".join(app(environ, _start_response))
    status_code = int(captured[0][0].split(" ", 1)[0])
    return status_code, json.loads(chunks.decode("utf-8"))


def test_ml_service_adapter_ae_batch_lab_and_reconcile_contracts() -> None:
    """Adapter returns validated ServiceEnvelope payloads across AE coding and lab endpoints."""
    service = CILSafetyMLService()

    status, health = service.health_check(request_id="h-1")
    assert status == 200
    ServiceEnvelope.model_validate(health)
    assert health["data"]["ae_model"]["model_version"] == HYBRID_MODEL_VERSION
    assert health["data"]["locked_test_ready"] is False

    # AE single valid & safety paths
    s_ok, env_ok = service.handle_ae_code(
        {"verbatim": "Thrombocytopenia", "ae_seq": "1", "usubjid": "S1"},
        request_id="ae-1",
    )
    assert s_ok == 200
    ServiceEnvelope.model_validate(env_ok)
    assert env_ok["data"]["top_1_term_id"] == "CIL-AE-001"
    assert env_ok["data"]["review_status"] == ReviewStatus.AUTO_CODED.value

    s_amb, env_amb = service.handle_ae_code({"verbatim": "N/V", "ae_seq": "2", "usubjid": "S1"})
    assert s_amb == 200
    assert env_amb["data"]["review_status"] == ReviewStatus.AMBIGUOUS.value

    s_neg, env_neg = service.handle_ae_code(
        {"verbatim": "No nausea today", "ae_seq": "3", "usubjid": "S1"}
    )
    assert s_neg == 200
    assert env_neg["data"]["review_status"] == ReviewStatus.REVIEW_REQUIRED.value

    # Validation error -> 422 envelope
    s_bad, env_bad = service.handle_ae_code({"verbatim": "   ", "ae_seq": "4", "usubjid": "S1"})
    assert s_bad == 422
    ServiceEnvelope.model_validate(env_bad)
    assert env_bad["success"] is False

    # Batch AE inference
    s_batch, env_batch = service.handle_ae_batch(
        [
            {"verbatim": "low plts", "ae_seq": "B1", "usubjid": "S1"},
            {"verbatim": "low hb", "ae_seq": "B2", "usubjid": "S1"},
        ]
    )
    assert s_batch == 200
    assert env_batch["data"]["count"] == 2
    assert [r["top_1_term_id"] for r in env_batch["data"]["results"]] == ["CIL-AE-001", "CIL-AE-004"]

    # Lab normalise, grade (Creatinine PENDING & Platelets G3), and reconciliation prep
    s_norm, env_norm = service.handle_lab_normalise(
        {"analyte": "PLATELETS", "original_value": 45000.0, "original_unit": "/µL", "original_lln": 150000.0}
    )
    assert s_norm == 200
    assert env_norm["data"]["normalised_value"] == 45.0
    assert env_norm["data"]["normalised_unit"] == "10^9/L"

    s_creat, env_creat = service.handle_lab_grade(
        {"analyte": "CREATININE", "original_value": 180.0, "original_unit": "µmol/L", "lln": 60.0}
    )
    assert s_creat == 200
    assert env_creat["data"]["grade"] == int(CTCAEGrade.PENDING)
    assert env_creat["data"]["grading_status"] == GradingStatus.PENDING_CLARIFICATION.value

    s_rec, env_rec = service.handle_lab_reconciliation_prepare(
        [
            {
                "USUBJID": "RZ-SIM-001-EVAL-01",
                "LBSEQ": "1",
                "LBTEST": "PLATELETS",
                "LBRESN": 20.0,
                "LBUNIT": "10^9/L",
                "LBSTNRLO": 150.0,
                "LBDTC": "2024-03",
            },
            {
                "USUBJID": "RZ-SIM-001-EVAL-02",
                "LBSEQ": "2",
                "LBTEST": "CREATININE",
                "LBRESN": 220.0,
                "LBUNIT": "µmol/L",
                "LBSTNRLO": 60.0,
                "LBDTC": "2024-05-10",
            },
        ]
    )
    assert s_rec == 200
    assert env_rec["data"]["eligible_count"] == 1
    assert env_rec["data"]["unresolved_count"] == 1
    assert env_rec["data"]["records"][0]["is_partial_date"] is True


def test_wsgi_preview_dispatch_routes_and_error_codes() -> None:
    """Local WSGI preview handles health, AE/lab POST routes, 400 JSON, 404, 405, and 422."""
    service = CILSafetyMLService()
    app = create_ml_preview_wsgi_app(service=service)

    c_h, b_h = _invoke_wsgi(app, "GET", "/health")
    assert c_h == 200
    assert b_h["data"]["lab_rule_version"] == LAB_RULE_VERSION

    c_ae, b_ae = _invoke_wsgi(
        app,
        "POST",
        "/api/v1/ai/cil-safety/ae/code",
        {"verbatim": "thrombocytopaenia", "ae_seq": "W1", "usubjid": "S1"},
    )
    assert c_ae == 200
    assert b_ae["data"]["top_1_term_id"] == "CIL-AE-001"

    c_batch, b_batch = _invoke_wsgi(
        app,
        "POST",
        "/api/v1/ai/cil-safety/ae/code/batch",
        {"requests": [{"verbatim": "N/V", "ae_seq": "B1", "usubjid": "S1"}]},
    )
    assert c_batch == 200
    assert b_batch["data"]["results"][0]["review_status"] == ReviewStatus.AMBIGUOUS.value

    c_lab, b_lab = _invoke_wsgi(
        app,
        "POST",
        "/api/v1/ai/cil-safety/lab/grade",
        {"analyte": "HAEMOGLOBIN", "original_value": 6.5, "original_unit": "g/dL", "lln": 12.0},
    )
    assert c_lab == 200
    assert b_lab["data"]["grade"] == int(CTCAEGrade.GRADE_3)

    c_rec, b_rec = _invoke_wsgi(
        app,
        "POST",
        "/api/v1/ai/cil-safety/lab/reconcile-prepare",
        {
            "records": [
                {
                    "USUBJID": "S1",
                    "LBSEQ": "9",
                    "LBTEST": "NEUTROPHILS",
                    "LBRESN": 400.0,
                    "LBUNIT": "/uL",
                    "LBSTNRLO": 1800.0,
                    "LBDTC": "2024-05-10",
                }
            ]
        },
    )
    assert c_rec == 200
    assert b_rec["data"]["records"][0]["grade"] == int(CTCAEGrade.GRADE_4)

    # Error handling matrix: 400, 404, 405, 422
    c_400, b_400 = _invoke_wsgi(app, "POST", "/api/v1/ai/cil-safety/ae/code", raw_bytes=b"{bad json")
    assert c_400 == 400 and b_400["error"]["code"] == "MALFORMED_JSON"

    c_404, b_404 = _invoke_wsgi(app, "GET", "/nonexistent")
    assert c_404 == 404 and b_404["error"]["code"] == "NOT_FOUND"

    c_405, b_405 = _invoke_wsgi(app, "POST", "/health", {})
    assert c_405 == 405 and b_405["error"]["code"] == "METHOD_NOT_ALLOWED"

    c_422, b_422 = _invoke_wsgi(
        app,
        "POST",
        "/api/v1/ai/cil-safety/lab/grade",
        {"analyte": "GLUCOSE", "original_value": 5.0, "original_unit": "mmol/L", "lln": 3.9},
    )
    assert c_422 == 422 and b_422["success"] is False
