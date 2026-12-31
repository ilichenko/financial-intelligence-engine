---
name: fie-integration
description: Verify FastAPI report workflows against real disposable PostgreSQL and pgvector, including migrations, PDF persistence, citations, vectors and deletion. Use for integration testing, storage changes or a full project audit.
---

# Integration checks

From the repository root run the full suite with branch coverage in a private PostgreSQL cluster.

    .venv/bin/python .agents/skills/fie-integration/scripts/check.py

Requires PostgreSQL server tools on PATH and pgvector installed for that server version. The runner uses a private Unix socket, a fresh data directory, a restricted application role and temporary uploads. It applies migrations twice to check repeatability. It supplies both database URLs itself. Never point a test at a user's report database. If the sandbox blocks PostgreSQL startup, retry the same isolated command with the required permission.

Check that the PostgreSQL tests actually ran. Trace an authenticated upload through extraction, a fresh store, cited answer, PDF retrieval, vector ranking and deletion. Verify cascading deletes and model isolation. Keep external inference and SEC requests separate from this offline check. Inspect skipped tests and failing coverage before reporting success. On interrupted cleanup, identify the exact temporary cluster by its data directory before stopping it.
