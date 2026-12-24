"""Run the Skill client against an isolated MCP process without a database."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

SCRIPT = Path(__file__).resolve().parents[1] / ".agents/skills/fie-research/scripts/read_facts.py"


@pytest.fixture
def skill_project(tmp_path: Path) -> Path:
    app = tmp_path / "app"
    app.mkdir()
    (app / "__init__.py").write_text("")
    (app / "mcp_server.py").write_text("""from mcp.server.fastmcp import FastMCP
server = FastMCP("Skill fixture")
@server.tool()
def list_saved_reports() -> list[dict[str, str]]:
    return [dict(document_id="one", company_name="Firm", fiscal_year="2025"),
            dict(document_id="two", company_name="Firm", fiscal_year="2025")]
@server.tool()
def get_financial_facts(document_id: str) -> dict[str, object]:
    if document_id == "missing":
        raise ValueError("Report not found")
    facts = [] if document_id == "empty" else [dict(
        raw_value="1,234", period_label="2025", page_number=12,
        metric="revenue", unit_context="USD in millions", table_index=1, row_index=2)]
    return dict(document_id=document_id, filename="fixture.pdf", facts=facts)
server.run(transport="stdio")
""")
    return tmp_path


def call(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--project-root", str(project), *arguments],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_skill_client_lists_ambiguous_reports_without_picking(skill_project: Path) -> None:
    response = call(skill_project)
    assert response.returncode == 0, response.stderr
    assert [row["document_id"] for row in json.loads(response.stdout)["result"]] == ["one", "two"]


def test_skill_client_preserves_values_and_citations(skill_project: Path) -> None:
    response = call(skill_project, "--document-id", "one")
    assert response.returncode == 0, response.stderr
    result = json.loads(response.stdout)
    assert result["document_id"] == "one"
    assert result["facts"][0] == dict(
        raw_value="1,234",
        period_label="2025",
        page_number=12,
        metric="revenue",
        unit_context="USD in millions",
        table_index=1,
        row_index=2,
    )


def test_skill_client_distinguishes_empty_from_missing(skill_project: Path) -> None:
    empty = call(skill_project, "--document-id", "empty")
    assert empty.returncode == 0, empty.stderr
    assert json.loads(empty.stdout)["facts"] == []
    missing = call(skill_project, "--document-id", "missing")
    assert missing.returncode != 0
    assert "Report not found" in missing.stderr
    assert not missing.stdout


def test_skill_client_rejects_wrong_project(tmp_path: Path) -> None:
    response = call(tmp_path)
    assert response.returncode == 2
    assert "must contain app/mcp_server.py" in response.stderr
