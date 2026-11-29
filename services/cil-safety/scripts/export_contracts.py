"""Export the OpenAPI document and request JSON schemas into contracts/cil-safety/.

    cd services/cil-safety && python scripts/export_contracts.py

Run after any API change; the contract test fails if the committed file is stale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE))

from app.api import schemas  # noqa: E402
from app.config import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "contracts" / "cil-safety"


def build_openapi() -> dict:
    from app.main import create_app

    return create_app().openapi()


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def record_fixtures() -> None:
    """Call the real service (temp DB, seeded data) and save request/response examples."""
    import tempfile
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from app.config import API_PREFIX as P, load_settings
    from app.main import create_app
    from app.security.jwt_auth import issue_token

    with tempfile.TemporaryDirectory() as tmp:
        settings = replace(load_settings(), database_path=str(Path(tmp) / "fixtures.db"))
        h = lambda role: {"Authorization": f"Bearer {issue_token(settings, 'fixture-user', role)}",  # noqa: E731
                          "X-Request-ID": f"fixture-{role.lower()}"}
        ae_req = {"items": [
            {"verbatim": "thrombocytopaenia", "ae_seq": "FX-1", "usubjid": "RZ-SIM-001-SITE01-0001"},
            {"verbatim": "low plts", "ae_seq": "FX-2", "usubjid": "RZ-SIM-001-SITE01-0001"},
            {"verbatim": "N/V", "ae_seq": "FX-3", "usubjid": "RZ-SIM-001-SITE01-0001"},
        ]}
        lab_req = {"items": [
            {"analyte": "PLATELETS", "original_value": 45000, "original_unit": "/µL", "lln": 150000},
            {"analyte": "HAEMOGLOBIN", "original_value": 75, "original_unit": "g/L", "lln": 120},
            {"analyte": "CREATININE", "original_value": 300, "original_unit": "µmol/L"},
        ]}
        with TestClient(create_app(settings)) as c:
            calls = {
                "health": ("GET", "/health", None, {}),
                "ae_code": ("POST", "/ae/code", ae_req, h("SAFETY_PHYSICIAN")),
                "labs_grade": ("POST", "/labs/grade", lab_req, h("SAFETY_PHYSICIAN")),
                "timeline": ("GET", "/subjects/RZ-SIM-001-SITE01-0001/timeline", None, h("CLINICAL_SCIENTIST")),
                "summary_full": ("GET", "/summary/ae-by-grade?page_size=5", None, h("SAFETY_PHYSICIAN")),
                "summary_clinops": ("GET", "/summary/ae-by-grade", None, h("CLINOPS")),
                "flags": ("GET", "/data-quality/flags?flag_type=RECONCILIATION_GAP&page_size=3", None,
                          h("DATA_MANAGER")),
                "review_queue": ("GET", "/review-queue?page_size=2", None, h("DATA_MANAGER")),
                "error_401": ("GET", "/summary/ae-by-grade", None, {}),
                "error_403": ("GET", "/subjects/RZ-SIM-001-SITE01-0001/timeline", None, h("CLINOPS")),
                "error_422": ("POST", "/ae/code", {"items": []}, h("SAFETY_PHYSICIAN")),
            }
            for name, (method, path, body, headers) in calls.items():
                r = c.request(method, P + path, json=body, headers=headers)
                write(OUT / "fixtures" / f"{name}.json", {
                    "request": {"method": method, "path": P + path, "body": body,
                                "headers": {k: ("Bearer <dev-token>" if k == "Authorization" else v)
                                            for k, v in headers.items()}},
                    "response": {"status": r.status_code, "body": r.json()},
                })


def main() -> None:
    write(OUT / "openapi.json", build_openapi())
    for name in ("AECodeBatchRequest", "LabGradeBatchRequest", "ConfirmRequest", "OverrideRequest"):
        write(OUT / "schemas" / f"{name}.schema.json", getattr(schemas, name).model_json_schema())
    if "--no-fixtures" not in sys.argv:
        record_fixtures()
    sys.stdout.write(f"wrote contracts to {OUT}\n")


if __name__ == "__main__":
    main()
