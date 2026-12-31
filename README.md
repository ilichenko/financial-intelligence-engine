# Financial Intelligence Engine

[![Tests](https://github.com/ilichenko/financial-intelligence-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/ilichenko/financial-intelligence-engine/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Coverage gate](https://img.shields.io/badge/coverage%20gate-%E2%89%A585%25-brightgreen)](pyproject.toml)
[![Ruff](https://img.shields.io/badge/lint-Ruff-261230?logo=ruff)](https://docs.astral.sh/ruff/)
[![Type checking](https://img.shields.io/badge/types-mypy-blue)](pyproject.toml)

An evidence-based financial research workspace. Upload annual reports, ask questions about one or more filings, and inspect the numbers, calculations and original PDF pages behind each answer.

![Research workspace showing reported amounts, calculated year-over-year changes and partial evidence from the fictional Northstar report](examples/workspace-preview.png)

## Quick start

Requires Python 3.12 or newer. The local demo needs no database, GPU or paid API.

```bash
git clone https://github.com/ilichenko/financial-intelligence-engine.git
cd financial-intelligence-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Set `APP_PASSWORD` in `.env`. Keep `AI_PROVIDER=extractive` and `RETRIEVAL_PROVIDER=bm25`, and leave `DATABASE_URL` empty for the demo.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000/) and sign in with the configured credentials. Upload the [fictional Northstar report](examples/northstar-annual-report.pdf) and try:

- How has profitability changed?
- Which costs increased most?
- What risks does the report name?
- How many spacecraft launched?

The last question demonstrates missing evidence. The [API reference](http://127.0.0.1:8000/docs) is available while the server is running.

## How it works

```mermaid
flowchart TD
    UI[Research workspace] --> API[FastAPI]
    API --> ING[PDF ingestion and table extraction]
    API --> WF[Research workflow]
    ING --> STORE[Report storage]
    WF --> RAG[BM25 / hybrid retrieval]
    WF --> FIN[Financial analysis and reconciliation]
    WF --> KG[Knowledge graph]
    WF --> AG[Bounded agents / LangGraph]
    RAG --> STORE
    FIN --> STORE
    KG --> STORE
    STORE --> PG[(PostgreSQL + pgvector, optional)]
    AG --> MODEL[Configured model]
    WF --> VERIFY[Evidence and calculation checks]
    VERIFY --> OUT[Answer with sources and audit trail]
```

The engine combines deterministic financial calculations with page-linked retrieval. Optional model synthesis is checked against source evidence. Results can be partial or unsupported when the report lacks sufficient information.

## Configuration

| Option | Purpose |
|---|---|
| PostgreSQL + pgvector | Set `DATABASE_URL`, enable the `vector` extension and run `python -m database.migrate` for persistent reports and vectors. Original PDFs are stored under `uploads/` or `REPORT_UPLOAD_DIR`. |
| Ollama | Set `AI_PROVIDER=local` and `LOCAL_MODEL` for local generation. Pull `nomic-embed-text` and set `RETRIEVAL_PROVIDER=hybrid` for semantic retrieval. |
| Cloud models | Configure `AI_PROVIDER=openai` or `AI_PROVIDER=vertex` with the corresponding credentials and model settings. Cloud requests may incur charges. |
| SEC discovery | Set `SEC_USER_AGENT` to a descriptive name and real contact email. |
| MCP | Install `.[mcp]` and run `python -m app.mcp_server` from a trusted local client. |

See [`.env.example`](.env.example) for settings. Cloud model integration requires verification in the target environment.

## Verification

```bash
python -m ruff check app scripts database .agents/skills tests
python -m ruff format --check app scripts database .agents/skills tests
python -m mypy
python -m pytest --cov=app --cov-branch
```

CI runs these checks with PostgreSQL and pgvector and builds the container. Coverage is measured with branches enabled and an 85% minimum gate. Set `TEST_DATABASE_URL` to a dedicated migrated test database for integration tests. See [evaluation](evaluation/README.md) for retrieval tests and [verification results](evaluation/reports/portfolio_verification.md) for the recorded portfolio check.

## Repository layout

```text
app/             API, research services and browser workspace
database/        PostgreSQL migrations
evaluation/      Evaluation cases and results
examples/        Synthetic report and workspace preview
infrastructure/  Terraform configuration
scripts/         Evaluation and operations utilities
tests/           Unit, API and integration tests
```

## Limitations

This is a single-user, localhost prototype using shared HTTP Basic credentials. Do not expose it directly to a network. Text-based annual reports are supported; scanned PDFs require OCR. Extraction can miss or misinterpret figures, so check important findings against the cited pages.

See [production readiness](PRODUCTION_READINESS.md) for deployment and security limitations.
