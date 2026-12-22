"""FilingLens MCP server: four read-only tools over the FL-M6 tool layer (FL-M6 T11).

    bash scripts/fl_m6_mcp.sh                  # stdio: what Claude Desktop launches through wsl.exe
    uv run --group api --group agents python -m filinglens.agents.mcp_server check

Built on the official MCP Python SDK (`mcp` 2.3.0, MIT): `MCPServer`, one `@mcp.tool()` per tool,
stdio transport. The tools are `agents.tools.Tools`, the same code the analyst crew uses:

- search_filings(company, query, fiscal_years?, k=10): Item 1A excerpts of one company's 10-Ks
  (exact per-company dense search, reranked), each with its SEC filing URL;
- get_financials(company, fiscal_years): revenue, operating income, net income, margins and growth
  from fct_financials, with the accession each value came from;
- compare_peers(company, k=5, fiscal_year?): FL-M3's peer recommender, optionally with each peer's
  figures for one year;
- extract_risks(company, fiscal_year, query, k=3): risk category, severity and first-seen year of
  the top excerpts, labeled by the local FL-M4 student on vLLM (model-made, not checked).

Read-only, three ways: every tool only runs SELECTs; the database session is set to
`default_transaction_read_only = on`, so a write would fail in Postgres itself; and each tool is
annotated read_only_hint / not destructive (a hint for the client, not a control).

Errors: arguments are checked by the SDK against the type hints, then by agents.tools (ranges,
lengths, a company in the 300-company universe). An agents.tools ToolError becomes an MCP tool
error whose message the model reads; any other exception reaches the client only as the SDK's
generic "Error executing tool <name>", with no detail.

The server never calls Gemini. stdout is the protocol channel, so nothing here prints to it; the
check step writes bench/mcp_check.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from filinglens.agents.tools import MAX_K, MAX_PEERS, ToolError, Tools

SERVER_NAME = "filinglens"
INSTRUCTIONS = (
    "Read-only research tools over the 10-K filings of 300 US public companies (fiscal years "
    "2018-2025): risk-factor excerpts, reported financials, peer companies and risk labels. "
    "Name a company by ticker (e.g. DAL) or CIK. Fiscal years are four-digit years. Every excerpt "
    "and figure carries the SEC filing it came from; cite those URLs."
)
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
EXTRACT_PROMPT = Path("docs/labeling/silver_prompt.md")  # the prompt the FL-M4 student learned
CHECK_OUT = Path("bench/mcp_check.json")

Company = Annotated[str, Field(description="Ticker (e.g. DAL) or SEC CIK number, as text")]
Years = Annotated[list[int], Field(description="Fiscal years, e.g. [2022, 2023]; at most 8")]


async def _guard(call) -> dict[str, Any]:
    """agents.tools errors -> MCP tool errors (the model sees the message)."""
    try:
        result = call()
        return await result if asyncio.iscoroutine(result) else result
    except ToolError as error:
        raise McpToolError(str(error)) from None


def build_server(tools: Tools) -> MCPServer:
    mcp = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    async def search_filings(
        company: Company,
        query: Annotated[str, Field(description="What to look for, e.g. 'fuel price risk'")],
        fiscal_years: Annotated[
            list[int] | None, Field(description="Only these fiscal years; omit for all")
        ] = None,
        k: Annotated[int, Field(description=f"Excerpts to return, 1-{MAX_K}")] = 10,
    ) -> dict[str, Any]:
        """Search one company's 10-K risk factors (Item 1A); returns ranked excerpts with their
        fiscal year and SEC filing URL."""
        return await _guard(lambda: tools.search_filings(company, query, fiscal_years, k))

    @mcp.tool(annotations=READ_ONLY)
    async def get_financials(company: Company, fiscal_years: Years) -> dict[str, Any]:
        """Revenue, operating income, net income, margins and revenue growth as reported in the
        company's 10-Ks, with the filing each value came from; missing values are marked."""
        return await _guard(lambda: tools.get_financials(company, fiscal_years))

    @mcp.tool(annotations=READ_ONLY)
    async def compare_peers(
        company: Company,
        k: Annotated[int, Field(description=f"Peers to return, 1-{MAX_PEERS}")] = 5,
        fiscal_year: Annotated[
            int | None, Field(description="Add each peer's figures for this fiscal year")
        ] = None,
    ) -> dict[str, Any]:
        """The company's most similar peers (risk-factor text and financial ratios), optionally
        with each peer's figures for one fiscal year."""
        return await _guard(lambda: tools.compare_peers(company, k, fiscal_year))

    @mcp.tool(annotations=READ_ONLY)
    async def extract_risks(
        company: Company,
        fiscal_year: Annotated[int, Field(description="One fiscal year, e.g. 2023")],
        query: Annotated[str, Field(description="Which risks, e.g. 'regulation'")],
        k: Annotated[int, Field(description="Excerpts to label, 1-5")] = 3,
    ) -> dict[str, Any]:
        """Label the top risk-factor excerpts for a query with category, severity (1-3) and the
        year the risk first appeared; labels are model-made by a small local model."""
        return await _guard(lambda: tools.extract_risks(company, fiscal_year, query, k))

    return mcp


def local_server() -> tuple[MCPServer, Tools]:
    """The laptop setup: compose Postgres (read-only session), int8 encoder, reranker sidecar,
    vLLM student for extract_risks (the FL-M5 router's extraction route)."""
    from filinglens.agents.crew import VLLM_MODEL, VLLM_URL
    from filinglens.agents.rerank import RERANK_URL
    from filinglens.agents.tools import PgDb, local_tools
    from filinglens.serve.backends import OpenAICompatBackend

    vllm = OpenAICompatBackend("vllm", VLLM_URL, VLLM_MODEL)
    tools = local_tools(RERANK_URL, vllm.chat, EXTRACT_PROMPT.read_text())
    assert isinstance(tools.db, PgDb)
    tools.db.con.execute("SET default_transaction_read_only = on")
    return build_server(tools), tools


CHECK_CALLS: list[tuple[str, dict[str, Any]]] = [
    (
        "search_filings",
        {"company": "DAL", "query": "fuel price volatility", "fiscal_years": [2023]},
    ),
    ("get_financials", {"company": "DAL", "fiscal_years": [2022, 2023]}),
    ("compare_peers", {"company": "DAL", "k": 3, "fiscal_year": 2023}),
    ("extract_risks", {"company": "DAL", "fiscal_year": 2023, "query": "fuel prices", "k": 2}),
    ("search_filings", {"company": "ZZZZ", "query": "anything"}),  # expected: a tool error
]


async def run_check() -> dict:
    """Every tool once through an in-process MCP client on the real data, plus one bad call."""
    from mcp import Client

    from filinglens.agents.tools import PgDb

    server, local = local_server()
    calls = []
    async with Client(server) as client:
        listed = (await client.list_tools()).model_dump(by_alias=True, exclude_none=True)
        for name, args in CHECK_CALLS:
            started = time.perf_counter()
            result = (await client.call_tool(name, args)).model_dump(by_alias=True)
            body = result.get("structuredContent") or {}
            calls.append(
                {
                    "tool": name,
                    "arguments": args,
                    "is_error": bool(result.get("isError")),
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                    "text": result["content"][0]["text"][:200] if result.get("isError") else None,
                    "items": {k: len(v) for k, v in body.items() if isinstance(v, list)},
                    "sec_urls": json.dumps(body).count("https://www.sec.gov/"),
                }
            )
    assert isinstance(local.db, PgDb)
    read_only = local.db.con.execute("SHOW default_transaction_read_only").fetchone()[0]
    tools = [
        {
            "name": t["name"],
            "annotations": t.get("annotations"),
            "required": t["inputSchema"].get("required"),
        }
        for t in listed["tools"]
    ]
    expected_error = [c["is_error"] for c in calls] == [False] * 4 + [True]
    return {
        "server": SERVER_NAME,
        "tools": tools,
        "calls": calls,
        "db_session_read_only": read_only,
        "ok": expected_error and read_only == "on" and len(tools) == 4,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", nargs="?", choices=["serve", "check"], default="serve")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.step == "serve":
        local_server()[0].run()  # stdio
        return
    body = asyncio.run(run_check())
    result = {
        "command": "python -m filinglens.agents.mcp_server check",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    CHECK_OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
