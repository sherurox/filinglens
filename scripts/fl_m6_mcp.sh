#!/usr/bin/env bash
# Start the FilingLens MCP server over stdio (FL-M6 T11). Claude Desktop runs this through wsl.exe.
# stdout is the MCP protocol channel: nothing here may print to it.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a  # the compose Postgres settings
exec "${UV:-$HOME/.local/bin/uv}" run --quiet --no-sync --group api --group agents \
    python -m filinglens.agents.mcp_server serve
