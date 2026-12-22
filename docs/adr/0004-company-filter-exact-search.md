# 0004: Search within one company, exactly, without a vector index

**Status:** accepted. **Decided:** 24 November 2026.

## Context

Risk-factor language is copied between companies, and filings say "we", not the company's name. A search over all companies therefore returns near-identical paragraphs from the wrong ones. The company is always known when a question is asked.

## Options

Share of development questions with a relevant passage in the top 10, using exact search:

| Option | Found | Basis |
|---|---|---|
| Search all companies | <!--n:recall_all-->0.2967<!--/n--> | measured |
| **Search the question's company** | <!--n:recall_company-->0.6758<!--/n--> | measured |
| Search the company and the fiscal year | <!--n:recall_company_year-->0.8846<!--/n--> | measured, but not usable: the year must be read from the question first |

For the search itself, three stores were compared on the same vectors: FAISS, pgvector and Qdrant.

## Decision

Always filter by company, and compare the question with every one of that company's passages. For serving, use Postgres with pgvector (added on 26 November), with an ordinary index on the company and **no** approximate vector index.

## Consequences

- Within one company there are only several hundred passages, so exact search is fast enough. pgvector's 95th percentile was <!--n:pgvector_filtered_p95_ms-->3.44<!--/n--> ms.
- An approximate index would have been worse as well as unnecessary: FAISS's graph index with a company filter returned fewer than 10 results for <!--n:hnsw_starved-->47<!--/n--> of 100 questions.
- One database holds the passages, the financial tables and the counters, so there is one less service to run.
- Questions that span companies need one search per company. The analyst crew does this; the public Ask page takes one company at a time.

**Evidence:** `bench/retrieval_dev_diagnostics.json`, `bench/vector_stores.csv`, `src/filinglens/retrieval/stores.py`.
