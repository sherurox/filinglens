# Architecture

FilingLens turns SEC 10-K filings into a company explorer and cited answers. It has two halves:

- **A batch half on one local machine:** downloads, Spark, dbt, model training, and labeling every risk paragraph. It writes files.
- **A small public half on free hosting:** a static website built from those files, and an API that does one search and one hosted model call per question.

The split is the main design decision. Everything that needs a GPU, much memory or much time happens before a visitor arrives, so the public half fits a free instance with 512 MB of memory.

The diagrams follow the [C4 model](https://c4model.com) (context, then containers), drawn as flowcharts. Why the parts were chosen is in the [decision records](adr/README.md); how the system fails and grows is in the [system design](SYSTEM_DESIGN.md); threats and controls are in the [security page](../SECURITY.md); measured results are in the [experiments log](EXPERIMENTS.md).

## Context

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

## Containers: the batch pipeline

Runs on the local machine. Each step writes files or tables that the next one reads, and records its counts in `bench/`. Training runs and the model registry are in a local MLflow.

```mermaid
flowchart TB
  accTitle: The batch pipeline
  accDescr: SEC filings are downloaded and split into two branches. Financial data goes through a PySpark job into a dbt star schema. Risk paragraphs go to the teacher, whose filtered labels train the student. The student tags every paragraph, and the export joins tags, financials and peers into files for the site.
  sec["SEC EDGAR"]
  subgraph ingest ["Data foundation, orchestrated by Dagster"]
    dl["Downloader<br/>asyncio, token bucket"]
    spark["PySpark job, writes<br/>Iceberg tables by fiscal year"]
    marts[("dbt star schema in DuckDB,<br/>BigQuery and Postgres")]
  end
  subgraph text [Text and labels]
    corpus[("Item 1A risk paragraphs,<br/>chunks and embeddings")]
    kg["Knowledge graph"]
  end
  subgraph models [Models]
    teacher["Teacher, 8B<br/>on Kaggle"]
    student["Student, 1.7B<br/>QLoRA, served by vLLM"]
  end
  tag["Batch risk tagging"]
  export["Explorer export<br/>checked against a JSON Schema"]
  site["site/src/data, in git"]

  sec --> dl --> spark --> marts
  dl --> corpus
  dl --> kg
  corpus --> teacher -->|filtered labels| student
  corpus --> tag
  student --> tag
  tag --> export
  marts --> export
  corpus -->|peers| export
  export --> site
```

| Step | Code | Size |
|---|---|---|
| Financial data to Iceberg | `src/filinglens/spark/fsds_to_iceberg.py` | <!--n:fsds_num_rows-->113,996,783<!--/n--> numeric facts |
| Star schema | `dbt/` | `fct_financials`, `dim_company`, `dim_period`, `dim_tag` |
| Risk paragraphs | `src/filinglens/extract/sections.py`, `src/filinglens/extract/risk_corpus.py` | from <!--n:paragraph_filings-->2,198<!--/n--> 10-Ks of <!--n:paragraph_companies-->294<!--/n--> companies |
| Risk tags | `src/filinglens/app/batch_tag.py` | <!--n:tagged_paragraphs-->201,516<!--/n--> paragraphs |
| Explorer export | `src/filinglens/app/export.py`, `src/filinglens/app/export_schema.json` | one file for each of <!--n:export_companies-->300<!--/n--> companies |

## Containers: the public product

```mermaid
flowchart TB
  accTitle: The public product
  accDescr: The browser loads pages from GitHub Pages and sends questions to the API on Render. The API encodes the question, reads three schemas in Neon Postgres and calls the Gemini API.
  browser["Browser"]
  subgraph gh [GitHub]
    pages["Website<br/>Astro Starlight, React islands<br/>GitHub Pages"]
    ghcr[("API image<br/>GHCR")]
  end
  subgraph render [Render, free web service]
    api["API<br/>FastAPI, 1 process"]
    enc["Query encoder<br/>bge-base, int8 ONNX, CPU"]
  end
  subgraph neon [Neon, free Postgres]
    demo[("demo: chunks and vectors")]
    cap[("api: daily model counter")]
    cost[("serve: one row per model call")]
  end
  gemini["Gemini API"]

  browser -->|"pages, company data"| pages
  browser -->|"POST /answer, CORS"| api
  ghcr -.->|deployed by tag| api
  api --- enc
  api --> demo & cap & cost
  api -->|"8 s limit, one retry"| gemini
```

- **The website never needs the API to show data.** Company pages, comparison, drift and the question gallery are static files. Only Ask calls the API, and it falls back to recorded answers.
- **The API holds no state of its own** beyond the per-address request windows and a second, per-process model counter. Losing the instance loses only those.
- **The database holds a subset:** <!--n:demo_companies-->77<!--/n--> companies and <!--n:demo_chunks-->59,263<!--/n--> chunks, to fit the free plan. Search is exact within one company (an index on the company, no approximate vector index).
- **Memory:** the image peaked at <!--n:api_mem_peak_mib-->204.9<!--/n--> MiB under a 512 MiB limit (`bench/render_gonogo.json`).

### One question, step by step

```mermaid
sequenceDiagram
  accTitle: One question, step by step
  accDescr: The browser wakes the API and sends the question. The API checks limits, searches the company's passages and takes one of today's answers from the counter. If the cap is reached it returns the passages; otherwise it calls Gemini, retries once if needed, records the cost and returns a cited answer.
  participant B as Browser
  participant A as API
  participant N as Neon
  participant G as Gemini
  B->>A: GET /health, repeated until the instance is awake
  B->>A: POST /answer {ticker, question}
  A->>A: body size, address limit, input checks
  A->>A: encode the question (ONNX)
  A->>N: exact search within the company, top 5
  A->>N: take one of today's answers
  alt cap reached, or the counter can't be reached
    A-->>B: 503 with the passages found
  else counted
    A->>G: rules, question and 5 numbered passages
    opt no answer in 8 s, or an overload error
      A->>G: one retry
    end
    A->>N: tokens, latency, list-price cost
    A-->>B: answer, citations with SEC links
  end
  Note over B: any refusal or error shows a recorded answer
```

The count is taken **before** the model call and never given back, so a failure can only make the cap stricter (`src/filinglens/api/quota.py`).

## Containers: the analyst crew and the MCP server

These run on the local machine only. They need the vLLM student, the reranker and the full local index.

```mermaid
flowchart TB
  accTitle: The analyst crew and the MCP server
  accDescr: A question goes through planner, retriever, context builder and writer to a checker in code. A correct draft becomes the answer. A failed draft goes back to the writer once and is withheld the second time. The retriever and the MCP server use the same read-only tools on a local Postgres.
  q(["Question"]) --> plan["Planner<br/>student on vLLM"]
  plan --> ret["Retriever"]
  ret --> ctx["Context builder<br/>token budget"]
  ctx --> write["Writer<br/>Gemini"]
  write --> check{"Numbers and<br/>citations correct?"}
  check -->|yes| ans(["Cited answer"])
  check -->|"no, first time"| write
  check -->|"no, again"| block(["Answer withheld"])
  mcp["MCP server, read-only"] --> tools
  ret --> tools["Tools: search_filings, get_financials,<br/>compare_peers, extract_risks"]
  tools --> pg[("Local Postgres<br/>marts, chunks, peers")]
```

The checker is ordinary code, not a model: every figure in the draft must match a value from the filings' financial data (`src/filinglens/agents/numbers.py`). The public `/answer` route does **not** use the crew.

## Where state lives

| State | Place | If it is lost |
|---|---|---|
| Raw filings, Iceberg tables, embeddings | `data/` on the local machine, not in git | Download and rebuild |
| Model registry and adapters | Local MLflow volume | Retrain; configurations and scores are in `bench/` |
| Labels, splits, human verdicts | `gold/`, in git | – |
| Measurements | `bench/`, in git | – |
| Explorer data | `site/src/data/`, in git | – |
| Demo index, daily counter, cost rows | Neon | Rebuild with `src/filinglens/api/demo_db.py`; the counter starts again at 0 |
| Encoder model files | GitHub release, hashes in `api-model.sha256` | Export again |

## Rules the code follows

- **Pure logic is kept apart from input and output.** Ranking metrics, the numbers checker, the rate limiter and the router's constraints take values and return values, so most tests need no database, GPU or network.
- **Heavy libraries are imported inside the function that needs them.** The same package runs in the API image, which has no PyTorch, and in the separate GPU environments.
- **The rule for a test run is committed before the run** (`bench/*_rule.json`), and each test split is used once.
- **Every cited number has a source.** `docs/numbers.toml` maps names to bench files, and CI fails if a document disagrees (`src/filinglens/bench/numbers.py`).

## What runs on every push

| Workflow | Checks |
|---|---|
| `.github/workflows/python-ci.yml` | ruff, tests with a coverage floor, mypy |
| `.github/workflows/security.yml` | known vulnerabilities, secrets in the whole history (also weekly) |
| `.github/workflows/docs-ci.yml` | cited numbers against `bench/` |
| `.github/workflows/eval-gate.yml` | recorded judge verdicts: faithfulness may not drop more than 3 points |
| `.github/workflows/dbt-ci.yml` | the dbt project parses for DuckDB and BigQuery |
| `.github/workflows/site-pages.yml` | site unit tests, build with page counts, browser tests, then the deploy |

Each workflow starts only for the paths it covers, except `security.yml`. The API image is built by hand with `.github/workflows/api-image.yml`, and the image tag is changed by hand in Render.

## Where things are in the repository

```
src/filinglens/
  ingest/     EDGAR client (asyncio + httpx, token bucket), universe, 10-K and FSDS downloaders, BigQuery load
  spark/      FSDS -> Iceberg (local) or Delta (Databricks), partitioned by fiscal year
  sql/        copy of the marts to Postgres; EXPLAIN before/after runner
  features/   ratio features (pandas apply, NumPy, Numba) and their benchmark
  extract/    Item 1A splitter, sampling, silver labels, kappa, table pages, OCR and VLM table
              extraction, prompted baseline, entity resolution, synthetic Q&A, blind hand-labeling
              tool, entity hand-check tool
  kg/         Exhibit 21 download, EX-21 and signature parsers, graph build (NetworkX, Postgres)
  train/      teacher inputs and Kaggle driver helpers, confidence, filter, SFT data, QLoRA trainer,
              MLflow helpers, dev evaluation, paired bootstrap, Optuna search, DPO pairs and trainer
  retrieval/  chunks, graded queries, embeddings, FAISS / pgvector / Qdrant stores and benchmark,
              ranking metrics, reranker, offline A/B (power analysis, cluster bootstrap), peers
  serve/      merge, quantization (llm-compressor), GGUF client, vLLM wrapper, load generator, GPU
              monitor, ONNX reranker and query encoder, backends (OpenAI-compatible, Gemini), router
              inputs, LP router and greedy baseline, cost meter (Postgres + OpenTelemetry),
              tracing setup (OTLP), Jaeger trace checker
  api/        FastAPI app (/health, /ready, /companies, /search, /answer, /costs; /crew local only),
              int8 query encoder, demo database, public-API hardening (CORS, body cap, request log),
              per-address rate limiter, daily Gemini cap, go/no-go and outside checks, live Ask check
  app/        batch risk tagging, explorer export and its JSON Schema, gallery and recorded answers
  agents/     analyst crew (Workflows), questions, tools and their tables, reranker sidecar,
              context builder, numbers checker, scoring, budget sweep, MCP server, guardrails,
              red-team cases and report
  eval/       hallucination check, fairness slices (public float), drift inputs, test and Evidently
              report, RAGAS run with a record/replay judge cache, baseline and CI gate, agreement and
              Cohen's kappa, the re-label agreement report
  bench/      dbt run_results summary
site/             the website (Astro Starlight, React islands); data in src/data, browser tests in e2e/
dagster_project/  Dagster assets and the backfill report
dbt/              staging -> intermediate -> marts (DuckDB and BigQuery targets), tests, docs
gold/             silver risk-paragraph splits, table pages with truth, master company table,
                  synthetic Q&A, retrieval queries, analyst questions, red-team cases, human labels and
                  verdicts in gold/human/ (all committed; "gold" is the spec's directory name)
eval_cache/       RAGAS samples and the recorded judge replies and vectors (replayed by the CI gate)
sql/              8 queries, their index changes, plans, RESULTS.md
infra/terraform/gcp/  BigQuery datasets (state in HCP Terraform)
notebooks/        data profiling; the Databricks notebook; the Kaggle teacher driver; the FL-M5 router
scripts/          FL-M4 ablation runner, FL-M3 environment record, FL-M5 GGUF build, serving benchmark,
                  image measurement, FL-M6 MCP launcher, red-team runner, hand-scoring helper,
                  FL-M7 eval environment record, judge spot-check, red gate run, FL-M8 Cloud Run
                  free check and demo walk-through, FL-M9 stall probe
redteam/          promptfoo package lock, generated configs, the Python provider that runs the crew
Dockerfile        the API image (python:3.12-slim by digest, hash-pinned requirements-api.txt)
bench/            committed benchmark outputs (each records the command that made it)
docs/             milestones/ and adr/ (decision records), ARCHITECTURE, SYSTEM_DESIGN, RESULTS, REPRODUCE, COSTS, DEMO, SPEC, DATA, EXPERIMENTS, MODEL_CARD, LABELING_GUIDE, LATER, labeling prompts, dbt docs site
data/             git-ignored: downloads, Iceberg warehouse, DuckDB file
```
