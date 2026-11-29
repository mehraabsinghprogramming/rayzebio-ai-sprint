"""End-to-end on the TRACKED 8-row fixtures (data/fixtures/sample_*.csv).

Proves the service starts and serves real results with no generated data at all:
DATA_DIR points at an empty directory, so startup falls back to the fixtures.
"""

from __future__ import annotations

import csv
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security.jwt_auth import issue_token
from tests.conftest import REPO_ROOT, TEST_SECRET

FIXTURES = REPO_ROOT / "data" / "fixtures"


@pytest.fixture(scope="module")
def fx(tmp_path_factory, ml_gateway):
    tmp = tmp_path_factory.mktemp("fixture_e2e")
    settings = replace(Settings(), jwt_secret=TEST_SECRET, database_path=str(tmp / "fx.db"),
                       data_dir=str(tmp / "empty"), fixtures_dir=str(FIXTURES))
    with TestClient(create_app(settings, ml=ml_gateway)) as client:
        yield client, settings


def _h(settings, role):
    return {"Authorization": f"Bearer {issue_token(settings, 'fx-user', role)}"}


def test_startup_loads_tracked_fixtures(fx, api):
    client, _ = fx
    counts = client.get(api + "/health").json()["data"]["database"]["row_counts"]
    with (FIXTURES / "sample_dm.csv").open() as fh:
        n_dm = sum(1 for _ in csv.DictReader(fh))
    with (FIXTURES / "sample_ae.csv").open() as fh:
        n_ae = sum(1 for _ in csv.DictReader(fh))
    assert counts["subjects"] == n_dm and counts["adverse_events"] == n_ae


def test_fixture_flow_timeline_summary_flags_audit(fx, api):
    client, settings = fx
    with (FIXTURES / "sample_dm.csv").open() as fh:
        subj = next(csv.DictReader(fh))["USUBJID"]

    tl = client.get(api + f"/subjects/{subj}/timeline", headers=_h(settings, "CLINICAL_SCIENTIST"))
    assert tl.status_code == 200 and tl.json()["data"]["usubjid"] == subj

    summ = client.get(api + "/summary/ae-by-grade", headers=_h(settings, "SAFETY_PHYSICIAN")).json()["data"]
    assert summ["totals"]["total"] > 0

    flags = client.get(api + "/data-quality/flags", headers=_h(settings, "DATA_MANAGER"))
    assert flags.status_code == 200 and flags.json()["success"] is True

    audit = client.get(api + "/audit-log?action=DATA_LOADED", headers=_h(settings, "SAFETY_PHYSICIAN")).json()
    assert audit["data"]["items"][0]["new_value"]["source"] == "fixtures"
