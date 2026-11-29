"""The MCP server over the in-memory tool fakes, through the SDK's in-process client."""

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from test_agents_tools import FakeDb, FakeEmbedder, reply, reverse_reranker  # noqa: E402

from filinglens.agents.mcp_server import build_server  # noqa: E402
from filinglens.agents.tools import Tools  # noqa: E402

NAMES = {"search_filings", "get_financials", "compare_peers", "extract_risks"}
ANSWER = {
    "rationale": "r",
    "category": "regulatory_legal",
    "severity": 2,
    "first_seen_year": 2022,
    "unsure": False,
}


async def extractor(conv, schema, max_tokens):
    return reply(json.dumps(ANSWER))


def server(db=None, with_extractor=True):
    tools = Tools(
        db or FakeDb(),
        FakeEmbedder(),
        reverse_reranker,
        extractor if with_extractor else None,
        "rules" if with_extractor else None,
    )
    return build_server(tools), tools


def wire(model, exclude_none=False) -> dict:
    """The MCP wire form (camelCase, as a client receives it)."""
    return model.model_dump(by_alias=True, exclude_none=exclude_none)


def call(name, args, db=None, with_extractor=True) -> dict:
    srv, _ = server(db, with_extractor)

    async def go():
        async with Client(srv) as client:
            return wire(await client.call_tool(name, args))

    return asyncio.run(go())


def test_lists_exactly_four_read_only_tools_with_schemas():
    srv, _ = server()

    async def go():
        async with Client(srv) as client:
            return wire(await client.list_tools(), exclude_none=True)

    tools = {t["name"]: t for t in asyncio.run(go())["tools"]}
    assert set(tools) == NAMES
    for t in tools.values():
        assert t["annotations"]["readOnlyHint"] is True
        assert t["annotations"]["destructiveHint"] is False
        assert t["description"]
    assert set(tools["search_filings"]["inputSchema"]["required"]) == {"company", "query"}
    assert set(tools["get_financials"]["inputSchema"]["required"]) == {"company", "fiscal_years"}
    assert tools["compare_peers"]["inputSchema"]["required"] == ["company"]
    assert set(tools["extract_risks"]["inputSchema"]["required"]) == {
        "company",
        "fiscal_year",
        "query",
    }


def test_search_filings_returns_what_the_tool_layer_returns():
    got = call("search_filings", {"company": "DAL", "query": "fuel prices", "fiscal_years": [2023]})
    assert not got.get("isError")
    _, tools = server()
    direct = asyncio.run(tools.search_filings("DAL", "fuel prices", [2023], 10))
    assert got["structuredContent"] == json.loads(json.dumps(direct, default=str))
    assert all(h["filing_url"].startswith("https://www.sec.gov/") for h in direct["hits"])
    assert json.loads(got["content"][0]["text"])["company"]["ticker"] == "DAL"


def test_get_financials_and_compare_peers():
    fin = call("get_financials", {"company": "DAL", "fiscal_years": [2022, 2023]})
    assert not fin.get("isError") and len(fin["structuredContent"]["years"]) == 2
    peers = call("compare_peers", {"company": "DAL", "k": 1, "fiscal_year": 2023})
    assert not peers.get("isError")
    body = peers["structuredContent"]
    assert len(body["peers"]) == 1 and "financials" in body["peers"][0]


def test_extract_risks_labels_through_the_backend():
    pytest.importorskip("pandas")
    got = call("extract_risks", {"company": "DAL", "fiscal_year": 2023, "query": "rules", "k": 1})
    assert not got.get("isError")
    (risk,) = got["structuredContent"]["risks"]
    assert risk["category"] == "regulatory_legal" and risk["valid"]


def test_tool_layer_errors_reach_the_model_as_tool_errors():
    got = call("search_filings", {"company": "ZZZZ", "query": "anything"})
    assert got["isError"] and "unknown company" in got["content"][0]["text"]
    got = call("get_financials", {"company": "DAL", "fiscal_years": [1999]})
    assert got["isError"] and "fiscal" in got["content"][0]["text"].lower()
    got = call(
        "extract_risks", {"company": "DAL", "fiscal_year": 2023, "query": "x"}, with_extractor=False
    )
    assert got["isError"] and "not available" in got["content"][0]["text"]


def test_bad_argument_types_never_reach_the_tools():
    db = FakeDb()
    got = call("search_filings", {"company": "DAL", "query": "fuel", "k": "ten"}, db=db)
    assert got["isError"] and db.searches == []


def test_unexpected_failures_are_reported_without_detail():
    class Broken(FakeDb):
        def search(self, cik, vector, years, depth):
            raise RuntimeError("password=hunter2 at db-internal:5432")

    got = call("search_filings", {"company": "DAL", "query": "fuel"}, db=Broken())
    text = got["content"][0]["text"]
    assert got["isError"] and "hunter2" not in text and "db-internal" not in text
