"""Exercise MCP envelopes and shared extraction with deterministic reports."""

import asyncio
from unittest.mock import patch

import pytest

pytest.importorskip("mcp")

from mcp.server.fastmcp.exceptions import ToolError

from app import mcp_server
from app.services.document_store import InMemoryDocumentStore
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.pdf_reader import PageText


def test_mcp_facts_distinguishes_reported_cells_empty_report_and_unknown_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryDocumentStore()
    table = PositionedYearTable(
        page_number=2,
        years=("2025",),
        unit_context="USD in millions",
        rows=(FinancialTableRow("Total net sales", {"2025": "1,234"}),),
    )
    report = store.add("report.pdf", [PageText(2, "Statements", year_tables=(table,))])
    empty = store.add("empty.pdf", [PageText(1, "No financial statement here.")])
    monkeypatch.setenv("DATABASE_URL", "postgresql://test-only")

    async def check() -> None:
        with patch.object(mcp_server, "create_document_store", return_value=store):
            tools = await mcp_server.server.list_tools()
            tool = next(item for item in tools if item.name == "get_financial_facts")
            assert tool.inputSchema["required"] == ["document_id"]
            assert tool.annotations.readOnlyHint is True
            _, result = await mcp_server.server.call_tool(
                "get_financial_facts", {"document_id": report.document_id}
            )
            assert result["document_id"] == report.document_id
            assert result["facts"][0]["raw_value"] == "1,234"
            assert result["facts"][0]["page_number"] == 2
            assert result["facts"][0]["period_label"] == "2025"
            assert result["facts"][0]["unit_context"] == "USD in millions"
            _, result = await mcp_server.server.call_tool(
                "get_financial_facts", {"document_id": empty.document_id}
            )
            assert result["facts"] == []
            with pytest.raises(ToolError, match="Report not found"):
                await mcp_server.server.call_tool("get_financial_facts", {"document_id": "unknown"})

    asyncio.run(check())


def test_mcp_requires_shared_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="Set DATABASE_URL"):
        mcp_server.get_financial_facts("unknown")
