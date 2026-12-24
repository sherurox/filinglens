# FilingLens

[![python-ci](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml) [![security](https://github.com/sherurox/filinglens/actions/workflows/security.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/security.yml) [![site-pages](https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml) [![coverage: at least 69%](https://img.shields.io/badge/coverage-%E2%89%A569%25-blue)](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml)

**What do companies say could go wrong, and how has it changed?** FilingLens reads the annual reports (10-Ks) of 300 US companies. It sorts every risk paragraph into a category with a small language model trained for the project, puts the reported numbers next to it, and answers questions with links to the filings.

**[Open the website](https://sherurox.github.io/filinglens/)** · [Ask a question](https://sherurox.github.io/filinglens/ask/) · [How it is built](https://sherurox.github.io/filinglens/how-it-is-built/) · [Tech report](docs/TECH_REPORT.md) · [Demo videos](docs/DEMO.md) · [Changelog](CHANGELOG.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/site-home-dark.png">
  <img alt="The home page: thousands of small marks that spell 201,516, the number of risk paragraphs" src="docs/img/site-home-light.png">
</picture>

## What it does

- **Explore:** a page for each company with its financials, its risks by year, and similar companies. Compare up to three, or see how risks shifted since 2018.
- **Ask:** a question about one company's risks gets an answer from passages of its filings, each one linked. This works for [<!--n:demo_companies-->77<!--/n-->](bench/demo_db_build_neon.json) of the companies. If the live service is asleep or at its limit, recorded answers stand in.
- **Analyze, on the laptop:** a crew of agents answers harder questions. Code checks every figure against the reported numbers, and an answer that fails twice is withheld. The same tools work in Claude Desktop through MCP.

| A company's risks, year by year | How the system works |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/site-company-dark.png"><img alt="Delta's page: one block for each risk paragraph of 2020, with yellow for what grew since 2019" src="docs/img/site-company-light.png"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/site-system-dark.png"><img alt="The system as a map, from SEC filings to the website" src="docs/img/site-system-light.png"></picture> |

On the site, these pictures move.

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

All tables: [docs/RESULTS.md](docs/RESULTS.md). The story of each milestone: [M1](docs/milestones/m1-data-foundation.md), [M2](docs/milestones/m2-labels-and-extraction.md), [M3](docs/milestones/m3-retrieval.md), [M4](docs/milestones/m4-fine-tuning.md), [M5](docs/milestones/m5-serving.md), [M6](docs/milestones/m6-agents-and-mcp.md), [M7](docs/milestones/m7-evaluation.md), [M8](docs/milestones/m8-human-checks.md), [M9](docs/milestones/m9-product.md), [M10](docs/milestones/m10-checks-and-docs.md).

**Read these with care.** The category score measures agreement with labels written by another model, on [<!--n:m2_test_rows-->65<!--/n-->](bench/fields_zero_test.json) test paragraphs. The crew's score is one run, and three of its five checks are one person's judgment, suggested by an AI. More limits are on every milestone page and in the [model card](docs/MODEL_CARD.md).

## How it works

```mermaid
flowchart TB
  accTitle: FilingLens and its surroundings
  accDescr: Visitors use the public site and API over HTTPS. An analyst uses the MCP server on the laptop. The laptop downloads from SEC EDGAR, gets teacher labels from Kaggle and exports files to the public site. Both halves call the Gemini API.
  visitor(["Visitor<br/>reads the explorer, asks questions"])
  analyst(["Analyst<br/>uses an MCP client on the laptop"])
  subgraph fl [FilingLens]
    live["Public site and API"]
    local["Laptop: pipeline, models,<br/>analyst crew, MCP server"]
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

Everything heavy runs once, on one laptop with an 8 GB GPU, and writes files. The public part is a static site and one small API on free hosting. The full picture is in [ARCHITECTURE](docs/ARCHITECTURE.md), and the reasons are in [eleven decision records](docs/adr/README.md). Good places to start:

- [Search within one company, without a vector index](docs/adr/0004-company-filter-exact-search.md)
- [Commit the decision rule before each test run](docs/adr/0005-rules-before-test.md)
- [Ship the student trained on fewer rows](docs/adr/0006-distilled-student.md)
- [Let code check the agents' numbers](docs/adr/0009-crew-with-a-code-checker.md)

**Built with** Python, PySpark, Iceberg, dbt, Dagster, BigQuery, Postgres with pgvector, Qdrant, FAISS, PyTorch, QLoRA, vLLM, ONNX Runtime, MLflow, LlamaIndex Workflows, MCP, FastAPI, OpenTelemetry, Astro and React. It costs $0 to run: [docs/COSTS.md](docs/COSTS.md).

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

## Running the milestones

The commands are at the end of each milestone's page. What each one needs, and the order: [docs/REPRODUCE.md](docs/REPRODUCE.md).

- [FL-M1](docs/milestones/m1-data-foundation.md#reproduce)
- [FL-M2](docs/milestones/m2-labels-and-extraction.md#reproduce)
- [FL-M3](docs/milestones/m3-retrieval.md#reproduce)
- [FL-M4](docs/milestones/m4-fine-tuning.md#reproduce)
- [FL-M5](docs/milestones/m5-serving.md#reproduce)
- [FL-M6](docs/milestones/m6-agents-and-mcp.md#reproduce)
- [FL-M7](docs/milestones/m7-evaluation.md#reproduce)
- [FL-M8](docs/milestones/m8-human-checks.md#reproduce)
- [FL-M9](docs/milestones/m9-product.md#reproduce)
- [FL-M10](docs/milestones/m10-checks-and-docs.md#reproduce)

## Resources and teardown ($0)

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

## Provenance and license

- [PROVENANCE.md](PROVENANCE.md) lists every file as AI-assisted, hand-written or generated.
- Releases: [CHANGELOG.md](CHANGELOG.md). To cite the project, use [CITATION.cff](CITATION.cff).
- Deferred ideas are in [docs/LATER.md](docs/LATER.md).
- Code: Apache-2.0 ([LICENSE](LICENSE)). Data: SEC EDGAR (terms in [docs/DATA.md](docs/DATA.md)).
