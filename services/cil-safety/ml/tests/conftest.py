# services/cil-safety/ml/tests/conftest.py
"""Shared pytest configuration and fixtures for the CIL Safety ML test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Resolve services/cil-safety and repo root reliably regardless of working directory
CIL_SAFETY_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = Path(__file__).resolve().parents[4]

if str(CIL_SAFETY_DIR) not in sys.path:
    sys.path.insert(0, str(CIL_SAFETY_DIR))

from ml.config import StudyConfig  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root directory."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def cil_safety_dir() -> Path:
    """Return the services/cil-safety package root directory."""
    return CIL_SAFETY_DIR


@pytest.fixture(scope="session")
def synthetic_data_dir() -> Path:
    """Return the local synthetic dataset directory."""
    return REPO_ROOT / "data" / "synthetic"


@pytest.fixture
def study_config() -> StudyConfig:
    """Return a fresh default StudyConfig instance for RZ-SIM-001."""
    return StudyConfig()
