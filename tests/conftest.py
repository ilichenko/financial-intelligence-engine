"""Isolate test collection from the developer's local report library and models."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

# FastAPI constructs its store when routes are imported, before fixtures run.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")
os.environ["AI_PROVIDER"] = "extractive"
os.environ["RETRIEVAL_PROVIDER"] = "bm25"


@pytest.fixture
def report_pdf() -> Callable[[str], Path]:
    project_root = Path(__file__).resolve().parents[1]
    corpus_root = project_root / "documents"

    def resolve(relative_path: str) -> Path:
        path = project_root / relative_path
        if not corpus_root.is_dir():
            pytest.skip("Local report corpus is not checked out")
        if not path.is_file():
            raise FileNotFoundError(f"Local report corpus is incomplete: {relative_path}")
        return path

    return resolve
