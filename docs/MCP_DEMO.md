# FilingLens MCP server: Claude Desktop demo (FL-M6 T12)

**Video:** [fl-m6-mcp-demo.mp4](https://github.com/sherurox/filinglens/releases/download/fl-m6-mcp-demo/fl-m6-mcp-demo.mp4) (GitHub release [`fl-m6-mcp-demo`](https://github.com/sherurox/filinglens/releases/tag/fl-m6-mcp-demo)), recorded 28 Nov 2026 on the laptop with the Windows Snipping Tool. The first 12 seconds, before the demo starts, were cut on 22 Dec 2026; the rest is unchanged (61.8 seconds, no sound).

Claude Desktop (Windows) runs the FilingLens MCP server inside WSL over stdio and calls its four read-only tools. The server is `src/filinglens/agents/mcp_server.py` (official MCP Python SDK, `mcp` 2.3.0, MIT); the tool tests are `tests/test_agents_mcp.py` and the live check is `bench/mcp_check.json`.

## What the video shows

| # | Prompt | Tools Claude called | What came back |
|---|---|---|---|
| 1 | Delta Air Lines' (DAL) revenue and operating margin for the fiscal year that ended in 2023, and what its 10-K says about fuel price risk, with SEC links | `get_financials`, `search_filings` | FY2023 revenue, operating income and margin from `fct_financials`; Item 1A fuel-risk excerpts; the filing's sec.gov link (accession `0000027904-24-000003`) |
| 2 | DAL's three closest peers and their FY2023 net margins | `compare_peers` | The FL-M3 recommender's top three with each company's FY2023 figures |
| 3 | Cyber risk for ticker ZZZZ | `search_filings` | A tool error: `unknown company 'ZZZZ': not in the 300-company universe`; the model reports it and does not guess |

The answers in the video are written by Claude Desktop's model from the tool results. They do not pass through the analyst crew's numbers checker or citation check (that is D1's pipeline); the demo shows the MCP server and its tools.

## How to connect Claude Desktop (Windows + WSL)

1. Services up in WSL: the compose Postgres, the vLLM student (`extract_risks`) and the reranker sidecar (`search_filings`): `~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16`, then `PYTHONPATH=src ~/venvs/fl-train/bin/python -m filinglens.agents.rerank serve --device cuda` (vLLM first).
2. Add the server to Claude Desktop's config (`%APPDATA%\Claude\claude_desktop_config.json`; keep any existing keys):
   ```json
   {
     "mcpServers": {
       "filinglens": {
         "command": "wsl.exe",
         "args": ["-d", "Ubuntu", "--", "bash", "/home/<user>/code/filinglens/scripts/fl_m6_mcp.sh"]
       }
     }
   }
   ```
3. Quit Claude Desktop fully (tray icon → Quit; closing the window only hides it) and reopen it. `filinglens` then appears under **+ → Plugins**.

`scripts/fl_m6_mcp.sh` loads `.env` (the local Postgres settings) and starts the server with `uv run`. Nothing it runs writes to stdout, which is the protocol channel (checked: 0 bytes on stdout with empty input).

## Read-only by construction

Every tool runs SELECTs only; the database session is set to `default_transaction_read_only = on` (reported as `on` in `bench/mcp_check.json`); each tool carries `readOnlyHint: true` and `destructiveHint: false` (hints for the client, not a control). Bad arguments are rejected by the SDK's schema check or by `agents.tools` with a message the model can act on; any other exception reaches the client only as a generic error.

## Limits seen in the demo

- The tools cover Item 1A (risk factors) and reported figures only; for example, fuel hedging (Item 7A) is out of scope, and the model said so.
- Peers come from text and ratio similarity (FL-M3), not industry codes: for DAL the top three were one airline (UAL), UPS and Boeing.
- The server needs the local services running; it is a laptop demo, not a hosted endpoint.
