# M1: Data foundation

Download the filings, load 114 million reported numbers, and turn them into tables that can be tested.

## What

- An `asyncio` client that downloads 10-K documents from SEC EDGAR and never goes over the request limit.
- A Spark job that writes the SEC's Financial Statement Data Sets to Iceberg tables, partitioned by fiscal year.
- A dbt star schema (one fact table, three dimensions), built on DuckDB and again on BigQuery.
- Dagster to run the steps in order, eight hand-written SQL queries, and a benchmark of three ways to compute ratios.

## Why

Every later answer has to match a reported number, so the numbers come first. The filings are free and public, and the SEC asks for at most 10 requests a second: the client is limited to 8.

The marts are rebuilt from scratch every time. That costs a few minutes, and it means that one command restores everything if a table is lost. The reasons for Spark, Iceberg and dbt are in [decision 0002](../adr/0002-spark-iceberg-dbt.md).

## Results

| Part | Result |
|---|---|
| Downloads | <!--n:tenk_filings-->2,258<!--/n--> filings for <!--n:export_companies-->300<!--/n--> companies in <!--n:tenk_requests-->2,865<!--/n--> requests, never more than <!--n:tenk_max_per_s-->8<!--/n--> in any one second |
| Spark to Iceberg | <!--n:fsds_quarters-->35<!--/n--> quarters; <!--n:fsds_num_rows-->113,996,783<!--/n--> reported values and <!--n:fsds_pre_rows-->26,160,268<!--/n--> presentation rows in <!--n:spark_total_s-->186.4<!--/n--> s |
| The same job on Databricks, four quarters | <!--n:databricks_num_rows-->14,621,401<!--/n--> values, against <!--n:local_2025_num_rows-->14,621,401<!--/n--> on the laptop: the same. <!--n:databricks_s-->123.0<!--/n--> s there, <!--n:local_2025_s-->45.7<!--/n--> s here |
| Star schema on BigQuery | <!--n:fct_rows-->1,410,590<!--/n--> facts; <!--n:dbt_tests_pass-->37<!--/n--> tests passed, <!--n:dbt_tests_warn-->3<!--/n--> gave a warning, none failed; <!--n:dbt_seconds-->29.93<!--/n--> s |
| Dagster backfill of four quarters | Spark and dbt rebuilt in <!--n:backfill_spark_dbt_s-->221.7<!--/n--> s, with the same rows as before |

The three warnings are known oddities in the SEC's data, such as filings without a fiscal year. They are counted, not hidden.

**One index per query.** Each of the eight SQL queries was timed before and after adding one index. The gain runs from 2.99 times to 1,873.18 times ([all plans and timings](../../sql/RESULTS.md)).

**Ratios, three ways.** All three give the same values bit for bit.

| Rows | pandas `apply` | NumPy | Numba |
|---|---|---|---|
| 100,000 | – | <!--n:ratios_numpy_100k_s-->0.0023<!--/n--> s | **<!--n:ratios_numba_100k_s-->0.0013<!--/n--> s** |
| 1,000,000 | <!--n:ratios_apply_1m_s-->16.65<!--/n--> s | **<!--n:ratios_numpy_1m_s-->0.0327<!--/n--> s** | <!--n:ratios_numba_1m_s-->0.0438<!--/n--> s |

Numba is faster up to 100,000 rows and NumPy at a million. Why the order changes was not measured.

## Limits

- The star schema keeps the last reported value of every fact. Ratios of two years can then mix a restated year with one that wasn't. Until version 1.1.0 the company pages did that: <!--n:restated_companies-->57<!--/n--> companies were affected. They now use `features/own_filing.py`, which takes a whole year from one filing.
- The 300 companies are mostly large ones, 50 in each of six sectors. They don't stand for all US companies.
- Ratios cover <!--n:ratios_companies-->283<!--/n--> of the 300 companies. The others, mostly banks, report none of the revenue tags the job looks for.
- The Databricks run used four quarters, to keep the upload small. Its time and the laptop's compare different machines and table formats.
- Only the download is split by quarter. A backfill of one quarter still rebuilds every table.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup). The cloud steps use free plans only; how to remove each resource is in the [teardown table](../../README.md#resources-and-teardown-0).

Downloads are resumable, and every step can be rerun.

```bash
uv run python -m filinglens.ingest.universe            # 300-company universe -> dbt/seeds/universe.csv
uv run python -m filinglens.ingest.tenk                # 10-K documents (8 requests/s max)
uv run python -m filinglens.ingest.fsds                # FSDS quarterly zips, verified
uv run python -m filinglens.spark.fsds_to_iceberg      # Iceberg tables in data/warehouse
cd dbt && uv run dbt build && cd ..                    # star schema on DuckDB

# BigQuery sandbox
(cd infra/terraform/gcp && terraform init && terraform apply)
uv run python -m filinglens.ingest.load_bigquery       # universe subset -> filinglens_raw
cd dbt && uv run dbt build --target bigquery && uv run dbt docs generate --target bigquery --static && cd ..

# Postgres + hand-written SQL
docker compose up -d --wait
uv run python -m filinglens.sql.load_postgres
uv run python -m filinglens.sql.explain_bench

# Ratio features benchmark
uv run python -m filinglens.features.bench_ratios --note "power mode, plugged in"

# Dagster (UI on http://localhost:3000; launch backfills from the UI)
export DAGSTER_HOME="$PWD/data/dagster" && mkdir -p "$DAGSTER_HOME"
uv run dagster dev -f dagster_project/definitions.py
uv run python dagster_project/backfill_report.py
```

Databricks: upload the zips to a Unity Catalog volume, add this repo as a Git folder, and run `notebooks/databricks_fsds_to_delta.py` on serverless compute (see [DATA.md](../DATA.md)).
