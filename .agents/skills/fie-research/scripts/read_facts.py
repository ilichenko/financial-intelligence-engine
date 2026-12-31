"""Read saved reports or financial facts through an actual MCP stdio connection."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def read(project_root: Path, document_id: str | None) -> str:
    """Return the server's structured JSON or raise its reported tool error."""
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=project_root,
        env=dict(os.environ),
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            name = "get_financial_facts" if document_id is not None else "list_saved_reports"
            arguments = {"document_id": document_id} if document_id is not None else {}
            result = await session.call_tool(name, arguments)
            if result.isError:
                raise RuntimeError(result.model_dump_json(exclude_none=True))
            if result.structuredContent is None:
                raise RuntimeError("The MCP server returned no structured result.")
            return json.dumps(result.structuredContent, indent=2, ensure_ascii=False)


def main() -> None:
    """Run from the target project's virtual environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--document-id")
    arguments = parser.parse_args()
    root = arguments.project_root.resolve()
    if not (root / "app" / "mcp_server.py").is_file():
        parser.error("--project-root must contain app/mcp_server.py")
    print(asyncio.run(asyncio.wait_for(read(root, arguments.document_id), timeout=30)))


if __name__ == "__main__":
    main()
