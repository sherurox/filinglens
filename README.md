<h1 align="center">FilingLens</h1>

<p align="center"><strong>What do companies say could go wrong, and how has it changed?</strong></p>

<p align="center">
FilingLens reads the annual reports of 300 US companies, sorts every risk paragraph,<br>
shows what is new each year, and answers questions with links to the filings.
</p>

<p align="center">
<a href="https://sherurox.github.io/filinglens/"><strong>Open the website</strong></a> &nbsp;|&nbsp;
<a href="https://sherurox.github.io/filinglens/demo/"><strong>Watch the video</strong></a> &nbsp;|&nbsp;
<a href="https://sherurox.github.io/filinglens/ask/">Ask a question</a> &nbsp;|&nbsp;
<a href="https://sherurox.github.io/filinglens/how-it-is-built/">How it is built</a> &nbsp;|&nbsp;
<a href="docs/TECH_REPORT.md">Tech report</a>
</p>

<p align="center">
<a href="https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml"><img alt="python-ci" src="https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml/badge.svg"></a>
<a href="https://github.com/sherurox/filinglens/actions/workflows/security.yml"><img alt="security" src="https://github.com/sherurox/filinglens/actions/workflows/security.yml/badge.svg"></a>
<a href="https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml"><img alt="site-pages" src="https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml/badge.svg"></a>
<a href="https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml"><img alt="coverage: at least 69%" src="https://img.shields.io/badge/coverage-%E2%89%A569%25-blue"></a>
<a href="https://github.com/sherurox/filinglens/releases/latest"><img alt="latest release" src="https://img.shields.io/github/v/release/sherurox/filinglens"></a>
<a href="LICENSE"><img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
</p>

<p align="center">
<a href="https://sherurox.github.io/filinglens/demo/"><img width="960" alt="A silent preview of the walkthrough video. Click to watch it with sound: 6 minutes and 19 seconds" src="docs/img/video-preview.webp"></a>
</p>

| Companies | Risk paragraphs, each with a category | Reported values loaded | Money paid to run it |
|:---:|:---:|:---:|:---:|
| **[<!--n:export_companies-->300<!--/n-->](bench/export.json)** | **[<!--n:tagged_paragraphs-->201,516<!--/n-->](bench/batch_tag.json)** | **[<!--n:fsds_num_rows-->113,996,783<!--/n-->](bench/fsds_to_iceberg.json)** | **[$0](docs/COSTS.md)** |

## Why it exists

Every year, US public companies must tell investors what could go wrong. Much of that text comes back the next year with small changes, and the changes are what matter. A [study of twenty years of reports](https://www.nber.org/papers/w25084) found that companies that changed their wording went on to earn lower returns, and that investors seemed not to notice.

Reading it all is slow. A chatbot is fast, but when it isn't sure, it can fill the gap with a guess. FilingLens does the reading ahead of time, marks what grew, and keeps a link to the filing next to every answer.

## What you can do with it

| See what is new at one company | Watch a risk rise and fall over eight years |
|---|---|
| <img alt="Delta's page: the year 2020 is chosen, and the paragraphs that are new since 2019 turn yellow" src="docs/img/clip-company.webp"> | <img alt="A stack of eight yearly pages turns from 2019 to 2020, and paragraphs about the pandemic light up" src="docs/img/clip-years.webp"> |
| One block for each risk paragraph, yellow for what grew. [Open Delta's page](https://sherurox.github.io/filinglens/companies/dal/) | From 2018 to 2025, for all companies together. [Open Changes over time](https://sherurox.github.io/filinglens/drift/) |
| **Ask a question, get the sources** | **Follow a figure through its check** |
| <img alt="A question about fuel prices: the search finds five passages, and the answer links to each" src="docs/img/clip-ask.webp"> | <img alt="A map of the crew: the writer's draft goes to the checker, and a wrong draft goes back" src="docs/img/clip-check.webp"> |
| Works for [<!--n:demo_companies-->77<!--/n-->](bench/demo_db_build_neon.json) companies. If the live service is asleep, recorded answers stand in. [Ask](https://sherurox.github.io/filinglens/ask/) | A figure that doesn't match the reported one sends the draft back. A second failure means no answer. [See it move](https://sherurox.github.io/filinglens/how-it-is-built/) |

You can also [compare up to three companies](https://sherurox.github.io/filinglens/compare/), read [the crew's 30 test answers](https://sherurox.github.io/filinglens/gallery/) with their mistakes, and [use the tools inside Claude](#use-it-inside-claude).

It shows what to read before you decide. It is not investment advice.

## Results

Every number links to the file it was measured in, and [CI fails](.github/workflows/docs-ci.yml) if the two differ.

| Question | Result |
|---|---|
| Does fine-tuning help a small model? | Yes. Category score (macro-F1) [<!--n:base_test_f1-->0.6525<!--/n-->](bench/m4_test_comparison.json) before and **[<!--n:student_test_f1-->0.7948<!--/n-->](bench/m4_test_comparison.json)** after. That ties its 8B teacher ([<!--n:teacher_test_f1-->0.783<!--/n-->](bench/m4_test_comparison.json)) with a 1.7B model |
| Is a second ranking model worth its time? | Yes. NDCG@10 rose from [<!--n:ab_before-->0.4238<!--/n-->](bench/ab_test.json) to **[<!--n:ab_after-->0.5125<!--/n-->](bench/ab_test.json)** on [<!--n:ab_queries-->1,137<!--/n-->](bench/ab_test.json) test questions, under a rule committed beforehand |
| Can it run faster in 4 bits? | Yes. 95% of single requests finish within [<!--n:gptq_p95_c1-->0.5269<!--/n-->](bench/serving.csv) s instead of [<!--n:bf16_p95_c1-->0.9836<!--/n-->](bench/serving.csv) s, with no loss detected |
| How often is the crew right? | **[<!--n:crew_success-->21<!--/n-->](bench/agent_score_test_test.json) of [<!--n:crew_questions-->30<!--/n-->](bench/agent_score_test_test.json)** test questions pass all five checks. All [<!--n:figures_matched-->49<!--/n-->](bench/halluc_test.json) figures it stated match our table, but [one was wrong because the table was](docs/milestones/m6-agents-and-mcp.md#a-wrong-figure-that-passed), found and fixed in 1.1.1 |
| Does it resist planted instructions? | With guardrails, [<!--n:redteam_after_defended-->35<!--/n-->](bench/redteam_test_after.json) of [<!--n:redteam_after_n-->35<!--/n-->](bench/redteam_test_after.json) attacks were stopped; without, [<!--n:redteam_before_defended-->30<!--/n-->](bench/redteam_test_before.json) of [<!--n:redteam_before_n-->38<!--/n-->](bench/redteam_test_before.json) |
| Do the labels match a person's? | For categories, fairly well (kappa [<!--n:kappa_hand_silver_category-->0.7173<!--/n-->](bench/relabel_agreement.json)). For severity, barely ([<!--n:kappa_hand_silver_severity-->0.1422<!--/n-->](bench/relabel_agreement.json)), so the site doesn't show severity |
| How much data is behind it? | [<!--n:fsds_num_rows-->113,996,783<!--/n-->](bench/fsds_to_iceberg.json) reported values, loaded with Spark in [<!--n:spark_total_s-->186.4<!--/n-->](bench/fsds_to_iceberg.json) s, and [<!--n:tagged_paragraphs-->201,516<!--/n-->](bench/batch_tag.json) labeled risk paragraphs |

All tables: [docs/RESULTS.md](docs/RESULTS.md).

**Read these with care.** The category score measures agreement with labels written by another model, on [<!--n:m2_test_rows-->65<!--/n-->](bench/fields_zero_test.json) test paragraphs. The crew's score is one run, and three of its five checks are one person's judgment, suggested by an AI. More limits are on every milestone page and in the [model card](docs/MODEL_CARD.md).

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/site-system-dark.png"><img alt="The system as a map, from SEC filings to the website" src="docs/img/site-system-light.png"></picture>

1. **Collect.** The filings and all reported values come from the SEC. Spark loads the values, and dbt builds and tests the tables.
2. **Teach.** A large model labels examples, and a model almost five times smaller learns from them. The small one then labels every risk paragraph.
3. **Search.** Each search stays inside one company. On the local machine, a second model reads the best 50 passages again and reorders them.
4. **Check.** Agents plan, look things up and write a draft. Plain code, not a model, compares each figure with the reported one.
5. **Publish.** The results become files. The website is built from them, so it needs no server. Only the Ask page calls one small API.

```mermaid
flowchart TB
  accTitle: FilingLens and its surroundings
  accDescr: Visitors use the public site and API over HTTPS. An analyst uses the MCP server on the local machine. The local machine downloads from SEC EDGAR, gets teacher labels from Kaggle and exports files to the public site. Both halves call the Gemini API.
  visitor(["Visitor<br/>reads the explorer, asks questions"])
  analyst(["Analyst<br/>uses an MCP client locally"])
  subgraph fl [FilingLens]
    live["Public site and API"]
    local["Local machine: pipeline, models,<br/>analyst crew, MCP server"]
  end
  sec["SEC EDGAR<br/>filings and financial data sets"]
  gemini["Gemini API, free tier<br/>hosted language model"]
  kaggle["Kaggle<br/>GPU for the teacher model"]

  visitor -->|HTTPS| live
  analyst -->|MCP over stdio| local
  local -->|"at most 8 requests a second"| sec
  local -->|"exported files, in git"| live
  local -->|"teacher labels, once"| kaggle
  local --> gemini
  live --> gemini
  live -.->|links to filings| sec
```

Everything heavy runs once, on one local machine with an 8 GB GPU. The public part is a static site and one small API on free hosting.

### The models

| Model | Job | Where it runs | License |
|---|---|---|---|
| Qwen3-1.7B, trained for this project | Sorts risk paragraphs; plans the crew's work | Local GPU, in 4 bits on vLLM | Apache-2.0 |
| Qwen3-8B | The teacher: labels the training examples | Kaggle's free GPUs, once | Apache-2.0 |
| bge-base-en-v1.5 | Turns passages and questions into vectors | Local GPU; on the CPU in the public API | MIT |
| bge-reranker-base | Reads the best 50 passages again | Local GPU | MIT |
| Gemini 3.1 Flash-Lite | Writes the answers | Google's free plan | Hosted service |

**Download from Hugging Face:** [the trained model](https://huggingface.co/ShreyasKhandale/filinglens-risk-student-qwen3-1.7b) and [the labeled risk paragraphs](https://huggingface.co/datasets/ShreyasKhandale/filinglens-10k-risk-paragraphs).

What the trained model is for, and where it fails: [model card](docs/MODEL_CARD.md). Every other model and library: [data and licenses](docs/DATA.md).

### Built with

| Part | Tools |
|---|---|
| Data | PySpark, Apache Iceberg, dbt, DuckDB, Dagster, BigQuery, Databricks |
| Search | Postgres with pgvector, Qdrant, FAISS |
| Models | PyTorch, QLoRA, vLLM, llama.cpp, ONNX Runtime, MLflow |
| Agents | LlamaIndex Workflows, Model Context Protocol |
| Evaluation | RAGAS, Evidently, promptfoo |
| Service | FastAPI, Docker, OpenTelemetry, Terraform |
| Website | Astro, React, and moving pictures without an animation library |

## Use it inside Claude

FilingLens is also a plugin for Claude Desktop, through the Model Context Protocol (MCP). It adds four tools, and all of them can only read:

| Tool | What it does |
|---|---|
| `search_filings` | Finds passages in a company's filings, with links |
| `get_financials` | Returns reported figures by fiscal year |
| `compare_peers` | Finds the most similar companies and their figures |
| `extract_risks` | Names the risks in a passage |

The server needs the project's own database and models, so it runs on your machine and isn't hosted. Setup, prompts and a recording: **[step-by-step instructions](docs/MCP_DEMO.md)**.

## Quickstart

Check the published numbers yourself. You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer, but no GPU, account or key.

```bash
git clone https://github.com/sherurox/filinglens && cd filinglens
# every marked number in the documents against its measurement file
PYTHONPATH=src python3 -m filinglens.bench.numbers check README.md SECURITY.md docs/*.md docs/*/*.md
# the evaluation of the crew's answers, replayed from the recorded verdicts
RAGAS_DO_NOT_TRACK=true uv run --locked --group eval python -m filinglens.eval.rag gate
```

Or search the filings through the live API. It sleeps when nobody uses it, so the first call can take about half a minute.

```bash
curl -s -X POST https://filinglens-api-832c.onrender.com/search -H 'content-type: application/json' \
  -d '{"ticker": "AEP", "question": "What affects the ability to build generation capacity?", "k": 3}'
```

To build the site or run the whole pipeline: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Setup

- **Requirements:** Linux or WSL2, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12), and JDK 21 for Spark. Optional, depending on the step: Docker (Postgres), the gcloud CLI and Terraform (BigQuery), a Databricks Free Edition account.
- **Install and configure:**
  - `uv sync`
  - Create `.env` from `.env.example`: `SEC_USER_AGENT` (your name and email, required by SEC), `POSTGRES_PASSWORD`, and `GCP_PROJECT_ID`, `TF_VAR_project_id`, `TF_CLOUD_ORGANIZATION` for the BigQuery steps.
  - Load it with `set -a; source .env; set +a`.
- **Checks, as in CI:** `uv run ruff format --check . && uv run ruff check . && uv run pytest`

## Find your way around

| Folder | What is in it |
|---|---|
| `src/filinglens/` | The Python package: downloads, features, labels, search, training, serving, agents, evaluation, API |
| `dbt/` | Tables and their tests |
| `site/` | The website |
| `bench/` | Every measurement, failed runs included. The documents take their numbers from here |
| `gold/` | Labeled test sets and questions, with the split by company |
| `docs/` | Documents, decision records and one page for each milestone |
| `tests/` | Python tests; the website's own are in `site/tests/` and `site/e2e/` |

| If you want to know | Read |
|---|---|
| How the parts fit together | [Architecture](docs/ARCHITECTURE.md) |
| Why it was built this way | [Eleven decision records](docs/adr/README.md), for example [rules before tests](docs/adr/0005-rules-before-test.md) or [code that checks the agents' numbers](docs/adr/0009-crew-with-a-code-checker.md) |
| What happens when a part fails | [System design](docs/SYSTEM_DESIGN.md) |
| How it is protected | [Security](SECURITY.md) |
| What was tried, including what didn't work | [Experiments](docs/EXPERIMENTS.md) |
| How a wrong figure got past the checker | [One wrong figure](docs/posts/one-wrong-figure.md) |
| Everything in one document | [Tech report](docs/TECH_REPORT.md) |

The project was built in ten steps. Each has a page that says what was done, why, what came out and what its limits are:

| | Step | In short | Run it |
|---|---|---|---|
| [M1](docs/milestones/m1-data-foundation.md) | Data foundation | Download the filings, load the reported numbers, and test every table | [commands](docs/milestones/m1-data-foundation.md#reproduce) |
| [M2](docs/milestones/m2-labels-and-extraction.md) | Labels, tables and extraction | Find the risk paragraphs, label a sample, and set a baseline | [commands](docs/milestones/m2-labels-and-extraction.md#reproduce) |
| [M3](docs/milestones/m3-retrieval.md) | Retrieval and ranking | Find the right paragraph, and decide by a committed rule whether to rerank | [commands](docs/milestones/m3-retrieval.md#reproduce) |
| [M4](docs/milestones/m4-fine-tuning.md) | Fine-tuning a small model | Teach a 1.7B model from an 8B one on an 8 GB GPU | [commands](docs/milestones/m4-fine-tuning.md#reproduce) |
| [M5](docs/milestones/m5-serving.md) | Serving and routing | Serve the model in 4 bits, and choose where each request goes | [commands](docs/milestones/m5-serving.md#reproduce) |
| [M6](docs/milestones/m6-agents-and-mcp.md) | Agents and MCP | A crew whose figures are checked by code, and four tools for Claude | [commands](docs/milestones/m6-agents-and-mcp.md#reproduce) |
| [M7](docs/milestones/m7-evaluation.md) | Evaluation and monitoring | How well it works, for which companies, and whether that changes | [commands](docs/milestones/m7-evaluation.md#reproduce) |
| [M8](docs/milestones/m8-human-checks.md) | Human checks | Labels by a person, checks by hand, one more training method | [commands](docs/milestones/m8-human-checks.md#reproduce) |
| [M9](docs/milestones/m9-product.md) | The product | The website and a public API, for $0 and without a payment card | [commands](docs/milestones/m9-product.md#reproduce) |
| [M10](docs/milestones/m10-checks-and-docs.md) | Checks, documents and release | Numbers, links and accessibility checked on every push | [commands](docs/milestones/m10-checks-and-docs.md#reproduce) |

What each step needs, and the order: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Resources and teardown ($0)

FilingLens is built and hosted for $0, on free plans and one free trial. Every resource is listed with the reason it is free and the command that removes it.

<details>
<summary><strong>Show all resources and how to remove them</strong></summary>

| Resource | Created by | Free because | Teardown |
|---|---|---|---|
| BigQuery datasets `filinglens`, `filinglens_raw` (project with the BigQuery sandbox) | `infra/terraform/gcp` (state in HCP Terraform, local execution) | Sandbox: no billing account; 10 GB storage, 1 TB queries/month; tables expire after 60 days | `cd infra/terraform/gcp && terraform destroy` |
| HCP Terraform workspace `filinglens-gcp` | `terraform init` | Free tier: up to 500 managed resources | Delete the workspace in HCP Terraform (Settings → Destruction and Deletion) |
| Google Cloud project | Google Cloud console | No billing attached | `gcloud projects delete <project-id>` |
| Databricks schema `workspace.filinglens` (Delta tables, volume with the zips) | Catalog Explorer + `notebooks/databricks_fsds_to_delta.py` | Databricks Free Edition: no card, serverless with a daily quota | `DROP SCHEMA workspace.filinglens CASCADE` (done 17 Nov 2026) |
| Local Postgres (`compose.yaml`: schemas `marts` and `kg`) and Dagster home (`data/dagster`) | `docker compose up`, `dagster dev` | Local | `docker compose rm -sf postgres && docker volume rm filinglens_pgdata`; `rm -rf data/dagster` |
| Local Label Studio (`compose.yaml`) | `docker compose up -d labelstudio` (FL-M2 T4) | Local | `docker compose rm -sf labelstudio && docker volume rm filinglens_lsdata` (done 19 Nov 2026) |
| Hugging Face model cache (4 models, FL-M2) | vLLM downloads | Local disk | Remove the four `models--*` folders under `~/.cache/huggingface/hub` |
| Kaggle account `shreyask007`: private datasets `filinglens-teacher-inputs` and `filinglens-teacher-labels`, notebook `filinglens-teacher`, API token | Kaggle website + Kaggle CLI (FL-M4 T4) | Kaggle free tier: no card, about 30 GPU hours a week | Expire the API token (Kaggle → Settings → API) (done 7 Dec 2026); optionally delete both datasets and the notebook |
| Local MLflow server (`compose.yaml`, volume `filinglens_mlflowdata`: runs, registry, adapters) | `docker compose up -d mlflow` (FL-M4 T2) | Local | After exporting what the docs need: `docker compose rm -sf mlflow && docker volume rm filinglens_mlflowdata` |
| Local Qdrant (`compose.yaml`, volume `qdrantdata`) and the pgvector table `retrieval.chunk_vectors` in the local Postgres (FL-M3) | `docker compose up -d qdrant postgres`, `retrieval.build_indexes` | Local | `docker compose rm -sf qdrant && docker volume rm filinglens_qdrantdata`; `DROP SCHEMA retrieval CASCADE` in Postgres |
| FL-M3 embeddings and FAISS indexes (`data/interim/retrieval/`, git-ignored) and the Hugging Face cache for `bge-base-en-v1.5` and `bge-reranker-base` | `retrieval.embed`, `retrieval.build_indexes` | Local disk | `rm -rf data/interim/retrieval`; remove the two `models--BAAI--*` folders under `~/.cache/huggingface/hub` |
| Google Cloud project `filinglens-run-261127`: Cloud Run service `filinglens-api`, Artifact Registry repo `filinglens`, secrets `gemini-api-key` and `neon-database-url`, service account `filinglens-api` | `gcloud` (FL-M5 T13) | $300 trial credit, never upgraded (the trial ends about 25 Feb 2027 and then stops the project rather than billing it); Cloud Run free tier; at most 1 instance | `gcloud projects delete filinglens-run-261127` |
| Budget alert "filinglens-run 5 USD" (on the trial billing account) | Billing → Budgets & alerts (FL-M5 T13) | Budgets are free | `gcloud billing budgets list --billing-account="$GCP_BILLING"`, then `gcloud billing budgets delete <budget-id> --billing-account="$GCP_BILLING"`; optionally close the trial billing account (Billing → Account management) |
| Neon project `filinglens-demo` (schema `demo`, 324 MB) | Neon console + `python -m filinglens.api.demo_db build --tag neon` (FL-M5 T13) | Neon Free plan: no card | Neon Console → `filinglens-demo` → Settings → Delete project |
| Gemini API key (AI Studio project `filinglens`, Free tier) | Google AI Studio (FL-M5 T9) | Free tier, no billing linked | AI Studio → API keys → delete the key |
| Postgres schema `agents` in the local compose Postgres (203,200 chunks with vectors, 5,880 peer rows; 407,044,096 B) | `python -m filinglens.agents.tool_tables build` (FL-M6 T4) | Local | `DROP SCHEMA agents CASCADE` in Postgres |
| promptfoo and its local data (`redteam/node_modules`, `redteam/.promptfoo`); Node 22.23.5 from nvm | `npm ci`, the red-team runs (FL-M6 T13, T14) | Local; telemetry, sharing, updates and remote generation off | `rm -rf redteam/node_modules redteam/.promptfoo`; `nvm uninstall 22.23.5` |
| Claude Desktop config entry `mcpServers.filinglens` | by hand (FL-M6 T12) | Local | Remove the `filinglens` key from `%APPDATA%\Claude\claude_desktop_config.json`, then Quit and reopen Claude Desktop |
| GitHub release `fl-m6-mcp-demo` (the MCP demo video) | GitHub (FL-M6 T12) | Release assets on a public repository are free | `gh release delete fl-m6-mcp-demo --cleanup-tag --yes` |
| GitHub release `fl-m5-cloudrun-demo` (the Cloud Run demo video) | `gh release create` (FL-M8 T3) | Release assets on a public repository are free | `gh release delete fl-m5-cloudrun-demo --cleanup-tag --yes` |
| GitHub release `v1.0.0` (the project's release, with the tech report as a PDF) | `gh release create` (FL-M10 T15) | Release assets on a public repository are free | Meant to stay. `gh release delete v1.0.0 --cleanup-tag --yes` |
| GitHub release `v1.1.0` (the redesigned website, with the tech report as a PDF) | `gh release create` (FL-M10 T17) | Release assets on a public repository are free | Meant to stay. `gh release delete v1.1.0 --cleanup-tag --yes` |
| GitHub release `v1.1.1` (corrected growth and margins, with the tech report as a PDF) | `gh release create` (FL-M10) | Release assets on a public repository are free | Meant to stay. `gh release delete v1.1.1 --cleanup-tag --yes` |
| GitHub release `walkthrough-video` (the walkthrough video, 1080p, with captions) | `gh release create` (FL-M10 T14) | Release assets on a public repository are free | Meant to stay: every build of the site copies the video from it. `gh release delete walkthrough-video --cleanup-tag --yes`, and remove `site/scripts/get-video.mjs` from the build |
| Hugging Face account `ShreyasKhandale`: model `filinglens-risk-student-qwen3-1.7b` and dataset `filinglens-10k-risk-paragraphs` | `python scripts/huggingface/hf_export.py`, then `hf upload` | Public repositories are free: no card, no paid plan | Meant to stay. `hf repos delete ShreyasKhandale/filinglens-risk-student-qwen3-1.7b`; `hf repos delete ShreyasKhandale/filinglens-10k-risk-paragraphs --repo-type dataset`; `hf auth logout` |
| FL-M8 local files: DPO pairs and logs (`data/interim/dpo/`), DPO adapters including the two out-of-memory attempts (`data/interim/adapters/dpo-*`), the demo run folders and `/answer` counter (`data/interim/demo/`); MLflow experiment `fl-m8-dpo` in the local MLflow | `train.dpo_data`, `train.dpo`, `scripts/fl_m8_demo.sh` (FL-M8 T3, T8) | Local disk | `rm -rf data/interim/dpo data/interim/demo data/interim/adapters/dpo-*`; the MLflow row above |
| jq 1.8.1 (system package) | `sudo apt-get install -y jq` (FL-M8 T2) | Local | `sudo apt-get remove -y jq` |
| Local Jaeger (`compose.yaml`; traces in memory, gone when it stops) and its image `jaegertracing/jaeger:2.23.0` | `docker compose up -d jaeger` (FL-M7 T10) | Local | `docker compose rm -sf jaeger && docker image rm jaegertracing/jaeger:2.23.0` |
| Evidently venv `~/venvs/fl-evidently` | `uv venv` + `uv pip install` (FL-M7 T6) | Local | `rm -rf ~/venvs/fl-evidently` |
| Judge model link `data/interim/serve/qwen3-4b-awq` (points into the Hugging Face cache; `Qwen3-4B-AWQ` was already cached in FL-M2) | `ln -s` (FL-M7 T8) | Local disk | `rm data/interim/serve/qwen3-4b-awq` |
| GitHub branch `m7-gate-red` (the red gate run; never merged) | `git push` (FL-M7 T9) | Branches on a public repository are free | Keep while the run is cited; then `git push origin --delete m7-gate-red` |
| Local `.env` entries `GEMINI_API_KEY`, `NEON_DATABASE_URL`, `GCP_PROJECT`, `GCP_REGION`, `GCP_BILLING` | by hand | Local | Delete the lines after the cloud teardown |
| GitHub release `fl-m9-api-model` (the API image's model files: `bge-base.eager-opt-int8.onnx`, the int8 ONNX export of `BAAI/bge-base-en-v1.5` (MIT), and `bge-base.tokenizer.json`; hashes in `api-model.sha256`) | `gh release create` (FL-M9 T8) | Release assets on a public repository are free | `gh release delete fl-m9-api-model --cleanup-tag --yes` (the image workflow then can't rebuild) |
| GHCR package `ghcr.io/sherurox/filinglens-api` (public container image, one tag per build: the short commit SHA) | workflow `.github/workflows/api-image.yml`, run by hand (FL-M9 T8) | Public packages on GitHub Container Registry are free, and Actions minutes on a public repository are free | GitHub → your profile → Packages → `filinglens-api` → Package settings → Delete this package (or delete single versions there) |
| Local Docker image `filinglens-api:local` and the smoke-test container `fl-api-smoke` | `docker build`, `docker run` (FL-M9 T8) | Local | `docker rm -f fl-api-smoke; docker image rm filinglens-api:local` |
| Render free web service `filinglens-api` (image `ghcr.io/sherurox/filinglens-api:a237cba`; `a4df996` until FL-M10 T1b, `933a32f` until FL-M9 T15; its environment variables and the secrets `DATABASE_URL` and `GEMINI_API_KEY` live in Render's dashboard) and the Render account | Render Dashboard (FL-M9 T10) | Render Free instance type: 512 MB, 0.1 CPU, 750 free instance hours per workspace a month, spins down after 15 idle minutes. No payment method on file, so an overage suspends the service instead of billing | Render Dashboard → `filinglens-api` → Settings → Delete Web Service; optionally Account Settings → delete the account |
| Neon schema `api` (table `api.gemini_daily`, the public API's daily Gemini counter) and the public API's rows in `serve.requests`, in the Neon project `filinglens-demo` | the API on first use (FL-M9 T7, T9, T10) | Neon Free plan (as above) | `DROP SCHEMA api CASCADE` on Neon, or delete the Neon project (row above) |
| Local go/no-go container `fl-render-gonogo` (removed by the script after each run) | `python -m filinglens.api.gonogo run` (FL-M9 T9) | Local | `docker rm -f fl-render-gonogo` if a run was interrupted |
| GitHub Pages site `https://sherurox.github.io/filinglens/` (environment `github-pages`, built from `site/`) | `gh api -X POST repos/sherurox/filinglens/pages -f build_type=workflow` (FL-M9 T11), then the workflow `.github/workflows/site-pages.yml` on every push to `site/**` | GitHub Pages on a public repository is free | `gh api -X DELETE repos/sherurox/filinglens/pages` (unpublishes the site), then delete `.github/workflows/site-pages.yml` |
| Playwright's Chromium for the site tests (`~/.cache/ms-playwright`) and the system libraries it installs | `npx playwright install --with-deps --only-shell chromium` (FL-M9 T14) | Local | `rm -rf ~/.cache/ms-playwright` |
| Site dependencies and build output: `site/node_modules`, `site/dist`, `site/.astro` (Node 22.23.5 from nvm, as for promptfoo) | `npm ci`, `npm run build` in `site/` (FL-M9 T11) | Local | `rm -rf site/node_modules site/dist site/.astro` |

</details>

## Provenance and license

- **Who made it:** Shreyas Khandale, with AI assistance. [PROVENANCE.md](PROVENANCE.md) lists every file as AI-assisted, hand-written or generated.
- **Releases:** [CHANGELOG.md](CHANGELOG.md). Ideas for later: [docs/LATER.md](docs/LATER.md).
- **Cite it:** use [CITATION.cff](CITATION.cff), or "Cite this repository" on GitHub.
- **License:** the code is under Apache-2.0 ([LICENSE](LICENSE)). The filings come from SEC EDGAR (terms in [docs/DATA.md](docs/DATA.md)).
- **Found a problem?** Open an [issue](https://github.com/sherurox/filinglens/issues). For a security problem, see [SECURITY.md](SECURITY.md).
