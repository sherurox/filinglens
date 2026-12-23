# M3: Retrieval and ranking

Find the right paragraph for a question, and decide with a committed rule whether a second model should reorder the results.

## What

- <!--n:embed_rows-->203,200<!--/n--> passages of risk text, each turned into a vector.
- The same vectors in FAISS, pgvector and Qdrant, compared for quality and speed.
- A reranker: a second, slower model that reorders the best 50 results.
- An offline A/B test of the reranker, and a list of similar companies for each company.

## Why

Risk sections say "we" and not the company's name, and many paragraphs are nearly the same at every company. Searching everything therefore finds the right wording at the wrong company. Filtering by company first raises the share of questions with a right passage in the top 10 from <!--n:recall_all-->0.2967<!--/n--> to <!--n:recall_company-->0.6758<!--/n--> ([decision 0004](../adr/0004-company-filter-exact-search.md)).

The A/B rule was written and committed before the test questions were scored. Otherwise it is easy to pick the measure that happens to look good ([decision 0005](../adr/0005-rules-before-test.md)).

## Results

**The reranker ships.** NDCG@10 scores a list from 0 to 1 and rewards right passages near the top.

| | Value |
|---|---|
| Test questions | <!--n:ab_queries-->1,137<!--/n-->, about <!--n:ab_companies-->75<!--/n--> companies |
| NDCG@10 without and with the reranker | <!--n:ab_before-->0.4238<!--/n--> and **<!--n:ab_after-->0.5125<!--/n-->** |
| Gain | <!--n:ab_gain-->0.0888<!--/n--> (95% interval <!--n:ab_low-->0.0669<!--/n--> to <!--n:ab_high-->0.1099<!--/n-->) |
| Time to rerank, 95th percentile | <!--n:rerank_p95_ms-->246.63<!--/n--> ms; the rule allowed <!--n:ab_budget_ms-->500<!--/n--> ms |

In plainer terms, a right passage is in the top 10 for <!--n:ab_hits_before-->69%<!--/n--> of the questions without the reranker and for <!--n:ab_hits_after-->79%<!--/n--> with it. It is among the 50 for <!--n:ab_hits_depth-->87%<!--/n-->, and no reordering can go beyond that.

The rule asked for an interval above zero and a time within the budget. Both hold. The interval is computed over companies, not questions, because questions about one company are not independent.

**Vector stores.** With the company filter:

| Store | 95th percentile | Overlap with exact search |
|---|---|---|
| FAISS, exact | <!--n:store_flat_p95_ms-->0.488<!--/n--> ms | the reference |
| Qdrant | <!--n:store_qdrant_p95_ms-->1.154<!--/n--> ms | exact |
| pgvector | <!--n:pgvector_filtered_p95_ms-->3.44<!--/n--> ms | exact |
| FAISS, HNSW graph | <!--n:store_hnsw_p95_ms-->0.369<!--/n--> ms | <!--n:store_hnsw_filtered_overlap-->0.55<!--/n-->; <!--n:hnsw_starved-->47<!--/n--> of 100 searches returned fewer than 10 results |

The graph index is the fastest and the only one that fails: it walks past other companies' passages and runs out of steps. Without the filter, the three graph indexes overlap with exact search at <!--n:store_hnsw_overlap-->0.875<!--/n--> (FAISS), <!--n:store_pgvector_overlap-->0.903<!--/n--> (pgvector) and <!--n:store_qdrant_overlap-->0.98<!--/n--> (Qdrant).

**Similar companies.** For <!--n:peers_companies-->49<!--/n--> test companies, how often one of five suggestions has the same industry code:

| Method | Hit rate |
|---|---|
| Text and ratios | **<!--n:peers_combined-->0.898<!--/n-->** |
| Text only | <!--n:peers_text-->0.8571<!--/n--> |
| Ratios only | <!--n:peers_ratios-->0.3061<!--/n--> |
| Random | <!--n:peers_random-->0.1206<!--/n--> |

Almost all of the signal is in the text. The difference between the first two rows is two companies, too little to call.

## Limits

- The questions were written by a model from one paragraph each, and scored automatically. The scores say how well that paragraph is found, not how useful it is to an analyst.
- The test was sized to find a gain of <!--n:ab_mde-->0.03<!--/n-->, which takes <!--n:ab_n_independent-->663<!--/n--> independent questions. Questions about one company are related, so its expected power was between <!--n:ab_power_low-->0.5602<!--/n--> and <!--n:ab_power_high-->0.8694<!--/n-->.
- On the development questions the gain was smaller: <!--n:rerank_dev_before-->0.4368<!--/n--> to <!--n:rerank_dev_after-->0.488<!--/n-->.
- Speed was measured on one laptop, one question at a time.
- Industry codes are a rough measure of similarity: one code per company, rarely updated.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup).

`uv run` for the stores, the A/B statistics and the peers; `~/venvs/fl-train` (PyTorch, transformers) for embedding and reranking; `~/venvs/fl-gpu` (vLLM) to generate the extra test questions. Postgres (pgvector image), Qdrant and MLflow run in Docker.

```bash
TRAIN=~/venvs/fl-train/bin/python; GPU=~/venvs/fl-gpu/bin/python
docker compose up -d --wait mlflow postgres qdrant
bash scripts/fl_m3_env.sh "AC power, Best performance"           # bench/retrieval_env.txt
uv run python -m filinglens.retrieval.chunks                       # 203,200 chunks
uv run python -m filinglens.retrieval.queries                      # ret-dev / ret-test queries
$TRAIN -m filinglens.retrieval.embed corpus --note "..."
$TRAIN -m filinglens.retrieval.embed queries --split dev --note "..."
uv run python -m filinglens.retrieval.diagnose_dev                 # why the CIK filter
uv run python -m filinglens.retrieval.build_indexes --note "..."    # FAISS, pgvector, Qdrant
uv run python -m filinglens.retrieval.bench_stores --note "..."     # bench/vector_stores.csv (D1)
uv run python -m filinglens.retrieval.rerank candidates --split dev
$TRAIN -m filinglens.retrieval.rerank score --split dev --note "..." # bench/reranker.csv (D1)
# extra ret-test questions (T10a), then rebuild the query files
uv run python -m filinglens.retrieval.extra_queries prepare
$GPU -m filinglens.retrieval.extra_queries generate --model Qwen/Qwen3-4B-AWQ --gpu-memory-utilization 0.80 --enforce-eager
uv run python -m filinglens.retrieval.extra_queries finalize
uv run python -m filinglens.retrieval.queries
# A/B: rule from dev, commit it, then ret-test once
uv run python -m filinglens.retrieval.ab pilot --mde 0.03 --latency-budget-ms 500
git add bench/ab_rule.json bench/ab_power.json && git commit -m "pre-registered A/B rule"
$TRAIN -m filinglens.retrieval.embed queries --split test --allow-test --note "..."
uv run python -m filinglens.retrieval.rerank candidates --split test --allow-test
$TRAIN -m filinglens.retrieval.rerank score --split test --allow-test --note "..."
uv run python -m filinglens.retrieval.ab test --allow-test --note "..."
# peers: choose on train + dev, commit, then test once
uv run python -m filinglens.retrieval.peers select --note "..."
git add bench/peers_select.json && git commit -m "peers selection"
uv run python -m filinglens.retrieval.peers test --allow-test --note "..."
```
