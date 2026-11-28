"""Service test fixtures.

- Generates the seeded synthetic study (seed 42) into a temp dir once per session,
  so tests never depend on gitignored local files.
- Loads the real ML model once per session (about 6 s) and shares it.
- Each test module gets its own fresh SQLite database.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.config import API_PREFIX, Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.ml_gateway import MLGateway  # noqa: E402
from app.security.jwt_auth import issue_token  # noqa: E402
from ml.data_gen.generator import ClinicalDataGenerator  # noqa: E402

TEST_SECRET = "test-secret-not-for-production-0123456789abcdef"


@pytest.fixture(scope="session")
def study_dirs(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("study")
    synthetic, truth = root / "synthetic", root / "ground_truth"
    ClinicalDataGenerator(seed=42).generate_all(output_dir=str(synthetic), ground_truth_dir=str(truth))
    return {"synthetic": synthetic, "ground_truth": truth}


@pytest.fixture(scope="session")
def ml_gateway() -> MLGateway:
    return MLGateway()


@pytest.fixture(scope="module")
def settings(tmp_path_factory, study_dirs) -> Settings:
    db = tmp_path_factory.mktemp("db") / "cil_test.db"
    return replace(
        Settings(),
        jwt_secret=TEST_SECRET,
        database_path=str(db),
        data_dir=str(study_dirs["synthetic"]),
        fixtures_dir=str(REPO_ROOT / "data" / "fixtures"),
        log_level="INFO",
    )


@pytest.fixture(scope="module")
def client(settings, ml_gateway):
    app = create_app(settings, ml=ml_gateway)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth(settings):
    def _headers(role: str, user: str = "test-user") -> dict[str, str]:
        return {"Authorization": f"Bearer {issue_token(settings, user, role)}"}

    return _headers


@pytest.fixture(scope="session")
def api() -> str:
    return API_PREFIX
