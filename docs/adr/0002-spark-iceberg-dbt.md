# 0002: Spark into Iceberg, then dbt tables that rebuild from scratch

**Status:** accepted. **Decided:** 16–17 November 2026.

## Context

The SEC publishes its financial data as quarterly zip files. Together they hold <!--n:fsds_num_rows-->113,996,783<!--/n--> numeric facts after removing duplicates. The project specification asked for Spark and Iceberg. The warehouse is the BigQuery sandbox, which is free without a card but forbids `INSERT`, `UPDATE`, `DELETE` and `MERGE`, and deletes tables after 60 days.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| dbt incremental models | Rebuilds only what changed | They need `MERGE` or `INSERT`, which the sandbox refuses | on paper |
| **dbt `table` and `view` models** | One command rebuilds everything, also after the 60 days | Every build does all the work | measured |
| Delta tables | The format Databricks Free Edition can write | Not the local default here | measured, on one rerun of four quarters |

## Decision

A PySpark job writes Iceberg tables partitioned by fiscal year. dbt builds the star schema from them as plain tables, with the same models on DuckDB locally and on BigQuery.

## Consequences

- The Spark job took <!--n:spark_total_s-->186.4<!--/n--> seconds for all quarters on the laptop, so a full rebuild is cheap enough to be the only mode.
- Reloading one quarter still rebuilds every Iceberg table, because a later quarter can replace a row from an earlier one.
- The local catalog is a folder on one disk. It has no locking service, so only one writer may run at a time.
- The rerun on Databricks gave the same row counts, which shows that the transforms don't depend on the table format.

**Evidence:** `bench/fsds_to_iceberg.json`, `bench/fsds_to_delta_databricks.json`, `bench/dbt_build_bigquery.json`, `src/filinglens/spark/fsds_to_iceberg.py`, `dbt/`.
