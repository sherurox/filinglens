# Demo videos

The parts of FilingLens that you can't try yourself on the website.

To try the product, use the [company pages](https://sherurox.github.io/filinglens/) or [ask a question](https://sherurox.github.io/filinglens/ask/).

## Claude Desktop with the FilingLens tools

**[Watch the video](https://github.com/sherurox/filinglens/releases/download/fl-m6-mcp-demo/fl-m6-mcp-demo.mp4)** (28 November 2026, 61.8 seconds, no sound)

Claude Desktop connects to the project's MCP server on the laptop and uses its read-only tools. It looks up Delta's revenue and what its filing says about fuel prices, finds Delta's closest peers, and gets an error for a company that isn't in the data. It reports that error and doesn't guess.

The answers in the video are Claude Desktop's own. They don't go through the checks of the [M6 crew](milestones/m6-agents-and-mcp.md). Setup and prompts: [MCP demo notes](MCP_DEMO.md).

## The first public API, on Cloud Run

**[Watch the video](https://github.com/sherurox/filinglens/releases/download/fl-m5-cloudrun-demo/fl-m5-cloudrun-demo.mp4)** (4 December 2026, 21.6 seconds, no sound)

Five requests to the API from [M5](milestones/m5-serving.md): health, companies, search, an answer with sources, and the cost meter. Each screen is up for about three seconds, so pause to read. Every response is saved in the repository: [Cloud Run demo notes](CLOUD_RUN_DEMO.md).

This service runs on a trial and will be taken down. The Ask page uses the newer API from [M9](milestones/m9-product.md).
