# Changelog

What changed in each release. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

Numbers are left out on purpose: they are in [the results](docs/RESULTS.md), next to the files they were measured in.

## [Unreleased]

The program and the measurements are the same as in 1.1.1.

### Added

- **A walkthrough video** of the whole project on the [demo page](docs/DEMO.md), with chapters, captions and its text.
- **Moving previews in the README**, cut from the video.
- **The trained model and the labeled risk paragraphs on Hugging Face**, with a runnable example. `scripts/huggingface/` holds the export script and the two pages.
- **A post about the wrong figure in 1.1.0**: how it got past the checker and how it was found. The gallery, the README and the page of milestone 6 link to it.

### Changed

- **A new README**: what the project is for, what it can do, the models, the tools for Claude, and a guide to the folders and documents. The long teardown table is folded.
- The website and the main documents say "local machine" where they said "laptop".
- The home page's title and description name the project and its author for search engines, and the footer says the project isn't connected to other products named FilingLens.

### Fixed

- The tech report's summary said that all figures the crew stated were correct. They matched our table, but one was wrong because the table was.
- Three documents gave the number of reports with a risk section as the source of the risk paragraphs. Nine of those reports have no paragraph of at least 30 words, so the paragraphs come from fewer reports, and from one company fewer.
- Several documents called the SQL queries hand-written. They are AI-assisted, as `PROVENANCE.md` has always said.
- The "Who wrote what" picture on the website counted four entries as written by hand that AI wrote or helped to write.
- Two documents said that ChatGPT's answers were read by hand. Claude read them against the filings.

## [1.1.1] - 2026-12-24

A correction: some growth figures and margins on the company pages were wrong.

### Fixed

- **Growth and margins of restated years.** When a company restated a year later, for example after a spin-off, that year was compared with a year on the old basis. Merck's revenue seemed to fall by 7.5% in 2019; the company reported growth of 11%. Every figure of a year now comes from the first annual report that covers it. How many companies were affected is in [the results](docs/RESULTS.md).
- **The same figures in the analyst crew and the MCP server.**

### Added

- **A correction next to the recorded answer about Merck** in the question gallery. Its text and score are unchanged.
- **A note under every company's figures** that says where they come from.
- **A test of ChatGPT with the same questions**, which is how the error was found, with its rule, answers and result.

### Changed

- Some margins are now empty, because the first report doesn't tag the figure they need.

## [1.1.0] - 2026-12-23

A new website: every page in the menu now has a moving picture, drawn from the project's own data or showing how the system works. The models, the measurements and the way the API works are the same as in 1.0.0.

### Changed

- **A new look for the website:** paper, ink and a yellow marker, in a light and a dark version.
- **A new home page** with moving pictures of the data: marks that spell the number of paragraphs and rebuild as years, risks and companies; a dot for every risk paragraph; a lens that sorts lines of text into risks; and a wall with a tile for each company. All can be paused, and they stand still for visitors who ask for less motion.
- **How it is built** is a new page: the system as a map in motion, in four stories, from filings to pages to checked answers. Architecture has the map too.
- **Changes over time** opens with a stack of eight years that can be turned, and **Ask** shows the search while the real request runs.
- **Each company page** opens with its marked-up filing: one block for every risk paragraph, and yellow for what grew. **Compare**, the **Question gallery** and **About** have moving pictures too.
- **How it is built** shows the models up close: the adapter, the reranker and the router. In **Failure and growth** you can switch parts off, and **Security** shows requests meeting the limits.
- **Every milestone, decision and evidence page** starts with a small moving picture made from that page's own numbers. The diagrams use the site's colors.
- **A line at the end of every page** says who made the site.
- **Moving pictures** have a pause button, and no animation library was added: the code is the project's own.

### Fixed

- **The tech report's PDF** no longer has an almost empty last page.
- **The accessibility check** now measures colors after they have settled. It could fail while tiles were fading between two themes.

## [1.0.0] - 2026-12-23

The first complete version, with all ten milestones. Each has a page that says what was built, why, what was measured and where it falls short.

### Added

- **Data foundation** ([M1](docs/milestones/m1-data-foundation.md)): a rate-limited SEC EDGAR client, a Spark job that writes Iceberg tables, a dbt star schema on DuckDB and BigQuery, and Dagster to run it all.
- **Labels and extraction** ([M2](docs/milestones/m2-labels-and-extraction.md)): a risk-factor parser, a labeled set of risk paragraphs, table reading with OCR and a vision model, company name matching, and a knowledge graph.
- **Retrieval** ([M3](docs/milestones/m3-retrieval.md)): three vector stores compared, a reranker chosen by an offline A/B test, and a list of similar companies.
- **A small model for the task** ([M4](docs/milestones/m4-fine-tuning.md)): a 1.7B student trained with QLoRA on labels from an 8B teacher.
- **Serving** ([M5](docs/milestones/m5-serving.md)): five number formats compared, a request router solved as a linear program, a cost meter and the first API.
- **Agents** ([M6](docs/milestones/m6-agents-and-mcp.md)): an analyst crew whose figures are checked by code, an MCP server for Claude Desktop, and prompt-injection tests.
- **Evaluation** ([M7](docs/milestones/m7-evaluation.md)): scored answers with a gate in CI, a drift report, checks by sector and company size, traces and a [model card](docs/MODEL_CARD.md).
- **Human checks** ([M8](docs/milestones/m8-human-checks.md)): labels by a volunteer, company matches checked by hand, and a DPO experiment that didn't help.
- **The product** ([M9](docs/milestones/m9-product.md)): [a website](https://sherurox.github.io/filinglens/) with a page for each company, and a public API behind its Ask page, both hosted for $0.
- **Checks and documents** ([M10](docs/milestones/m10-checks-and-docs.md)): type, coverage, vulnerability, secret, number, link and accessibility checks; [architecture](docs/ARCHITECTURE.md), [decision records](docs/adr/README.md), [security](SECURITY.md) and a [tech report](docs/TECH_REPORT.md).

### Known limits

- The risk labels were written by a model. The scores say how well another model agrees with them, not how often it is right.
- The test sets are small, and most results are single runs.
- Live answers are not evaluated for faithfulness, and Ask covers a part of the companies.
- Open security points are listed in [SECURITY.md](SECURITY.md#known-gaps), and postponed ideas in [docs/LATER.md](docs/LATER.md).

[1.1.1]: https://github.com/sherurox/filinglens/releases/tag/v1.1.1
[1.1.0]: https://github.com/sherurox/filinglens/releases/tag/v1.1.0
[1.0.0]: https://github.com/sherurox/filinglens/releases/tag/v1.0.0
