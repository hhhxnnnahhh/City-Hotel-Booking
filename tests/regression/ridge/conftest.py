"""Shared fixtures for the Ridge ADR tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MARKER = Path("data") / "processed" / "linreg" / "train_raw_features.csv"


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parent, *here.parents):
        if (base / MARKER).is_file():
            return base
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        if (base / MARKER).is_file():
            return base
    raise FileNotFoundError(f"Could not find {MARKER.as_posix()} upward from the tests folder.")


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def default_paths(project_root: Path):
    from src.regression.ridge.config import make_paths

    return make_paths(project_root=project_root)


@pytest.fixture(scope="session")
def train_frame(default_paths):
    from src.regression.ridge.data import load_train_raw

    return load_train_raw(default_paths)


@pytest.fixture(scope="session")
def train_sample(train_frame):
    return train_frame.sample(n=500, random_state=42).reset_index(drop=True)