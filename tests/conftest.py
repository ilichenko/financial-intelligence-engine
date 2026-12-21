"""Isolate test collection from the developer's local report library and models."""

import os

# FastAPI constructs its store when routes are imported, before fixtures run.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")
os.environ["AI_PROVIDER"] = "extractive"
os.environ["RETRIEVAL_PROVIDER"] = "bm25"
