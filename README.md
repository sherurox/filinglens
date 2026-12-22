# FilingLens

[![python-ci](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml) [![security](https://github.com/sherurox/filinglens/actions/workflows/security.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/security.yml) [![site-pages](https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml/badge.svg)](https://github.com/sherurox/filinglens/actions/workflows/site-pages.yml) [![coverage: at least 69%](https://img.shields.io/badge/coverage-%E2%89%A569%25-blue)](https://github.com/sherurox/filinglens/actions/workflows/python-ci.yml)

Reads US public-company filings from SEC EDGAR and answers analyst questions about them with cited numbers. Full specification: [docs/SPEC.md](docs/SPEC.md).

**Status:** nine of the spec's ten milestones are complete: **FL-M1 (data foundation)**, **FL-M2 (labels, OCR and extraction)**, **FL-M3 (retrieval, ranking and offline A/B)**, **FL-M4 (fine-tune and distill)**, **FL-M5 (serve, optimize and route)**, **FL-M6 (agents and MCP)**, **FL-M7 (evaluation, monitoring and responsible AI)**, **FL-M8 (close the spec)** and **FL-M9 (product)**. **Website:** https://sherurox.github.io/filinglens/ (company explorer, comparison, drift, question gallery and a live Ask page). Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md). The FL-M5 demo also runs on Cloud Run until the trial ends: [Live demo](#live-demo-fl-m5-cloud-run).

## FL-M1 results

Every number below comes from a committed output file, listed next to it. Details and commands are in [docs/DATA.md](docs/DATA.md).

| Part | Result | Evidence |
|---|---|---|
| Rate-limited EDGAR client | 2,258 original 10-Ks for 300 companies; 2,865 requests, **max 8 in any 1-second window** (SEC's limit: 10). A fake-clock test proves the limiter never exceeds it. | `bench/edgar_10k_download.json`, `tests/test_rate_limit.py` |
| FSDS → Iceberg (PySpark) | 35 quarters (2018q1–2026q3); `num` 113,996,783 rows, `pre` 26,160,268, `tag` 2,732,499, `sub` 238,543; partitioned by fiscal year; 186.4 s | `bench/fsds_to_iceberg.json` |
| Databricks Free Edition rerun | 2025q1–q4: identical rows and rows per fiscal year as the local run on the same zips; 123.0 s (serverless, Delta) vs 45.7 s (laptop, Iceberg) | `bench/fsds_to_delta_databricks.json`, `bench/fsds_to_iceberg_2025.json` |
| dbt star schema | `fct_financials` 1,410,590 rows + 3 dimensions; 40 tests. `dbt build` on BigQuery: PASS=48, WARN=3, ERROR=0; marts identical to DuckDB | `bench/dbt_build_bigquery.json`, [dbt docs site](docs/dbt/index.html) |
| BigQuery (sandbox) + Terraform | Universe subset loaded (1,377,700,562 bytes, 13.8% of the 10 GB cap); datasets created by Terraform, state in HCP Terraform | `bench/bigquery_load.json`, `infra/terraform/gcp/evidence/` |
| Hand-written SQL (Postgres 18) | 8 queries, each with EXPLAIN ANALYZE before/after one index: from ×2.99 to ×1873.18 | [sql/RESULTS.md](sql/RESULTS.md), [sql/README.md](sql/README.md) |
| Ratio features, three ways | 1M rows: pandas `apply` 16.65 s, NumPy 0.0327 s, Numba 0.0438 s; Numba fastest up to 100k rows; all three bit-for-bit equal | `bench/ratios.csv`, `bench/ratios.json` |
| Dagster orchestration | Download → Spark → dbt assets; backfill of 2025q1–q4 succeeded, re-downloaded zips byte-identical to the originals, Spark rows identical | `bench/dagster_backfill.json`, [asset graph](docs/img/dagster_asset_graph.png) |

**"Done when" (spec §4 M1):**
- [x] **D1:** the downloader test proves it never exceeds the rate limit (fake clock).
- [x] **D2:** the Iceberg tables exist, and DATA.md lists row counts, the partition layout and the runtime, both locally and on Databricks.
- [x] **D3:** `dbt build` passes in BigQuery, and the docs site is generated.
- [x] **D4:** 8 queries in `sql/`, each with EXPLAIN before/after and timing.
- [x] **D5:** the ratio benchmark table is in `bench/`.

## FL-M2 results

Labels in FL-M2 are **silver**: written by local open-weight models following the committed labeling guide, not by a person. F1 against them measures agreement with the labeling model. The spec asked for hand labels; the deviation and its consequences are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/DATA.md](docs/DATA.md).

| Part | Result | Evidence |
|---|---|---|
| Risk-factor corpus | Item 1A found in 2,207 of 2,258 10-Ks (295 of 300 companies); 201,516 paragraphs | `bench/risk_corpus.json` |
| Silver label set | 330 sampled paragraphs → 327 rows, split by company: train 191, dev 71, test 65; test split guarded in code | `gold/MANIFEST.json`, `bench/silver_*.json` |
| Labeler agreement | Cohen's kappa, Granite 4.1 3B vs Qwen3-4B (326 pairs): category 0.697 (95% CI 0.644–0.747), severity 0.303, first-seen year (quadratic) 0.781 | `bench/kappa.json` |
| Table extraction (40 test pages, 1,708 cells; truth from the HTML) | Cell accuracy: Tesseract OCR **0.7254**, Qwen3-VL-2B 0.5351, VLM with an OCR hint 0.4619 | `bench/tables_ocr_test_psm4.json`, `bench/tables_vlm_*_test_p2.json` |
| Prompted extraction baseline (what M4 must beat) | Qwen3-1.7B zero-shot on 65 test paragraphs: category macro-F1 **0.6295** (0.474–0.712), severity macro-F1 0.2832, first-seen year exact 0.4308 | `bench/fields_zero_test.json` |
| Entity resolution | Names filers used (FSDS) resolved to CIKs, checked against the filer's own CIK: precision 0.9861, recall 0.7884 on the held-out half; **97 of 100** sampled matches correct (Wilson 95% CI 0.916–0.990); master table of the 300 companies. FL-M8 hand check of the same 100 pairs: same registrant 97 / 100, same company **100 / 100** (Wilson 0.963–1.0) | `bench/entity_eval.json`, `bench/entity_precision.json`, `bench/entity_hand_precision.json`, `gold/company_master.csv` |
| Synthetic Q&A | 550 checked pairs from train-split companies only, all `synthetic=true`; leakage test 0 / 0 / 0 | `gold/synthetic/risk_qa.train.jsonl`, `bench/synthetic_qa.json` |
| Knowledge graph | 47,612 nodes (300 companies, 44,407 subsidiaries, 2,905 people), 47,757 edges, in Postgres edge tables; 203 people sign for 2+ of the 300 companies (SQL and NetworkX agree) | `bench/kg_stats.json`, `bench/kg_load.json` |

**"Done when" (spec §4 M2):**
- [x] **D1:** silver set exported with train/dev/test splits; the test split is never used for prompts or training (deviation: silver, not hand-labeled).
- [x] **D2:** kappa reported, between two model labelers rather than a human re-label (deviation); the labeling guide was committed before any label. FL-M8 adds the human re-label: category kappa 0.8565 between one volunteer's two passes, 0.7173 against the silver labels.
- [x] **D3:** table-extraction accuracy and baseline extraction F1 are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- [x] **D4:** entity-resolution precision on 100 pairs, checked against SEC CIKs rather than by hand (deviation). FL-M8 adds the hand check (FL-M8 results).

## FL-M3 results

Retrieval over the Item 1A text of 2,198 10-Ks (294 companies; 203,200 chunks), with synthetic questions graded automatically: scores measure finding the paragraph a question was written from, not a human relevance judgment. Every search is filtered to the question's company. Details in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/DATA.md](docs/DATA.md).

| Part | Result | Evidence |
|---|---|---|
| Embeddings | `bge-base-en-v1.5` (MIT), 203,200 × 768 in 424.5 s on the laptop GPU (fp16; min cosine to fp32 0.9999995) | `bench/embed_corpus.json` |
| Why filter by company | Exact recall@10 on ret-dev: 0.2967 over all chunks, 0.6758 within the question's company | `bench/retrieval_dev_diagnostics.json` |
| **Vector stores (D1)** | 100 ret-dev queries, filtered: FAISS Flat, pgvector 0.8.7 and Qdrant 1.20.2 all exact (tie-aware overlap 1.0; p95 0.488 / 3.44 / 1.154 ms); FAISS HNSW with a selector starves (47 of 100 searches < 10 results). Unfiltered HNSW tie-aware overlap: FAISS 0.875, pgvector 0.903, Qdrant 0.98 | `bench/vector_stores.csv`, `bench/index_build.json` |
| **Reranker (D1)** | `bge-reranker-base` (MIT) over the filtered dense top 50, 182 ret-dev queries: NDCG@10 0.4368 → 0.488, MRR@10 0.5264 → 0.5708; rerank p95 279.26 ms | `bench/reranker.csv`, `bench/reranker_dev.json` |
| Power analysis | Dev sd of the NDCG@10 difference 0.2752; 663 independent queries for a 0.03 gain at 80% power; company ICC 0.1434 (ANOVA) or 0.0297 (implied), so ret-test was grown to 1,137 queries over 75 companies | `bench/ab_power.json` |
| **Offline A/B (D2)** | Rule committed before the test run (`15b4381`). ret-test, 1,137 queries: NDCG@10 0.4238 → 0.5125, +0.0888 (company-cluster 95% CI 0.0669–0.1099, d_z 0.2854); rerank p95 246.63 ms ≤ 500 ms budget → **ship the reranker** | `bench/ab_rule.json`, `bench/ab_test.json`, MLflow `fl-m3-retrieval` |
| Peer recommender | Latest-10-K text + ratio ranks, α = 0.9 chosen on train + dev companies; 49 scored test companies, hit-rate@5 vs 4-digit SIC peers: combined 0.898 (0.8163–0.9796), text only 0.8571, ratios only 0.3061, random 0.1206 | `bench/peers_select.json`, `bench/peers.json` |

**"Done when" (spec §4 M3):**
- [x] **D1:** the vector-store comparison table and the reranker table are committed (`bench/vector_stores.csv`, `bench/reranker.csv`).
- [x] **D2:** the A/B write-up states the decision and why ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), FL-M3).

## FL-M4 results

A 1.7B student (Qwen3-1.7B, QLoRA on the 8 GB laptop GPU) distilled from an 8B teacher (Qwen3-8B-AWQ, run on Kaggle's free 2× T4). Labels are still silver, so scores are agreement with the silver labeler. Every FL-M4 comparison uses deterministic decoding (`--max-num-seqs 1`); see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for why.

| Part | Result | Evidence |
|---|---|---|
| Teacher labels (Kaggle, 2× T4) | 7,200 pool rows labeled in 7,098.4 s; 6,871 valid risks; **6,259 kept** by a filter fixed in advance (rule checks, first-token consistency, confidence ≥ 0.9, keyword heuristic) | `bench/teacher_run/`, `bench/teacher_filter.json` |
| Training memory (D2) | QLoRA NF4 + Liger fused cross-entropy: 4,096-token examples train in ≤ 4,180 MiB reserved on the 8 GB card (all 6,259 rows: 783 steps, 3.7 h, 4,118 MiB); VRAM capped so WSL can't spill silently | `bench/sft_*.json`, MLflow `fl-m4-sft` |
| Dev ablations (71 rows) | Base 0.6437, silver arm 0.6404, teacher arm (1,500 rows) **0.7414** category macro-F1; both arms, rank 8 and lr 1e-4 all tie; training on all 6,259 teacher rows dropped to 0.6411 (the student copies the teacher more closely: teacher agreement 0.859 → 0.901), so the 1,500-row adapter ships | `bench/fields_zero_dev_*.json`, `bench/compare_dev_*.json` |
| Optuna (8 trials, held-out teacher loss) | Best: r16, lr 4.86e-4 (loss 0.32874 vs 0.33982 for the default); on dev a tie (+0.0109, CI −0.0476 to 0.0763), so the default r16 / lr 2e-4 is kept | `bench/optuna.csv`, `bench/optuna.json` |
| **Test comparison (D1)** | Category macro-F1 on 65 test rows: base <!--n:base_test_f1-->0.6525<!--/n-->, teacher 0.783, fine-tuned student **<!--n:student_test_f1-->0.7948<!--/n-->**; JSON-valid 65 / 65 / 65 (rule-valid 64 / 64 / 65). Student vs base +0.1423 (95% CI 0.0276–0.2621); student vs teacher a tie | `bench/m4_test_comparison.json`, MLflow `fl-m4-compare` |
| Registry (D3) | `filinglens-risk-student` v1 (LoRA adapter for Qwen3-1.7B) with config, data version, git SHA and scores; registry copy verified by SHA-256 | MLflow registry |

**"Done when" (spec §4 M4):**
- [x] **D1:** one MLflow comparison of base prompted vs teacher vs fine-tuned student on the test split (macro-F1, JSON-valid rate).
- [x] **D2:** training curves and peak VRAM recorded.
- [x] **D3:** model and adapter in the registry; `docs/EXPERIMENTS.md` updated.

## FL-M5 results

The FL-M4 student (Qwen3-1.7B + LoRA) served five ways on the laptop, a cost router over three backends, a cost meter, and a small search-and-answer API deployed at $0. Settings were chosen on dev; each test split was run once under a rule committed before it (`bench/m5_*_rule.json`). Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#fl-m5-serve-optimize-and-route).

| Part | Result | Evidence |
|---|---|---|
| **Serving formats (D1)** | Merged BF16, FP8-dynamic, GPTQ-W4A16 and AWQ-W4A16 on vLLM 0.34 (RTX 5070 Laptop, 8 GB) and GGUF Q4_K_M on llama.cpp (CPU), 64 requests at concurrency 1 / 4 / 16, 0 errors. Output tokens/s at c=16: BF16 291.75, FP8 412.96, GPTQ <!--n:gptq_tokens_per_s_c16-->358.17<!--/n-->, AWQ 358.93, GGUF 18.24; p95 latency at c=1: 0.9836 / 0.6332 / 0.5269 / 0.5444 / 4.8413 s. Test macro-F1 (65 rows, once): BF16 0.7948, FP8 0.8011, GPTQ 0.8081, AWQ 0.7456, GGUF 0.7641; every difference from BF16 is "no difference detected" (paired bootstrap CIs include 0); all 65 / 65 rule-valid | `bench/serving.csv`, `bench/serving.png`, `bench/serving_commands.md`, rule `bench/m5_serving_rule.json` |
| ONNX reranker | `bge-reranker-base` exported to ONNX (fp16, CUDA): on all 1,137 ret-test queries NDCG@10 0.5123 vs 0.5125 for PyTorch (FL-M3's number reproduced), forward p50 184.98 ms vs 215.24 ms | `bench/reranker_onnx_test.json`, `bench/reranker_onnx.csv`, rule `bench/m5_onnx_rule.json` |
| Router inputs (dev) | Three backends × three request classes. Extraction macro-F1: vLLM GPTQ 0.7273, GGUF 0.6915, Gemini 0.7175 (Gemini p95 35.8576 s). Short Q&A token-F1 (182 questions): 0.5481 / 0.5385 / 0.4994. Long synthesis: only Gemini fits the 16,384-token context. Costs from Gemini list prices and electricity at the EIA US average | `bench/router_inputs.json`, `bench/qa_dev_*.json`, `bench/fields_zero_dev_gemini-3.1-flash-lite.json` |
| **Router (D2)** | Linear program (scipy HiGHS) vs a greedy baseline (`serve/greedy.py`, hand-written) on the same traffic (500 / 200 / 50 requests per day). GPU on: both $0.230640 / day. GPU off: the LP blends extraction across GGUF (192.31) and Gemini (307.69) to meet the accuracy floor exactly and routes everything for <!--n:router_gpu_off_usd_per_day-->$0.403769<!--/n--> / day; greedy spends Gemini's 500 requests/day on extraction and leaves the 50 long-synthesis requests unrouted. At 600 long-synthesis requests the LP is infeasible and names Gemini's daily cap | `notebooks/router.ipynb`, `bench/router_results.json`, `bench/router_sweep.png`, rule `bench/m5_router_rule.json` |
| Cost meter | Every model call writes a Postgres row and an OpenTelemetry GenAI span: a 251-request replay over the three backends gave 251 rows = 251 spans; list-price cost $0.0061083, 92.4% of it from Gemini's 40 requests | `bench/cost_meter_demo-20261126.json`, `bench/cost_meter_demo-20261126.png` |
| API query encoder | bge-base as int8 ONNX on 1 CPU thread: 109,361,320 B, p50 18.06 ms, ret-dev recall@10 0.2912 vs 0.2967 (drop 0.0055, within the pre-registered 0.01) | `bench/embed_onnx_check.json`, rule `bench/m5_embed_rule.json` |
| API image | python:3.12-slim (pinned by digest), no torch: 181,358,328 B in the registry, 447,714,271 B unpacked, healthy 1.27 s after `docker run`, runs as uid 10001 | `bench/api_image.json` |
| **Live demo (D3)** | Cloud Run + Neon + Gemini free tier, actual spend $0: see the next section | `bench/cloud_run_check.json`, `bench/demo_db_check_neon.json` |

**"Done when" (spec §4 M5):**
- [x] **D1:** `bench/serving.csv` and a chart are committed, with the exact command used.
- [x] **D2:** the router notebook shows constraints, solution and savings vs greedy on the same traffic mix.
- [x] **D3:** the Cloud Run URL works; teardown steps are in the README.

## Live demo (FL-M5, Cloud Run)

**URL:** https://filinglens-api-557912440708.us-east1.run.app (public, no key; scales to zero, so the first request after an idle period takes about 10 s).

**Demo video** (recorded 4 Dec 2026, FL-M8): [`fl-m5-cloudrun-demo.mp4`](https://github.com/sherurox/filinglens/releases/download/fl-m5-cloudrun-demo/fl-m5-cloudrun-demo.mp4), 21.6 s, release [`fl-m5-cloudrun-demo`](https://github.com/sherurox/filinglens/releases/tag/fl-m5-cloudrun-demo). The numbers it shows and the $0 check made before it: [docs/CLOUD_RUN_DEMO.md](docs/CLOUD_RUN_DEMO.md).

```bash
URL=https://filinglens-api-557912440708.us-east1.run.app
curl -s $URL/health
curl -s $URL/companies                       # the 77 demo companies
curl -s -X POST $URL/search -H 'content-type: application/json' \
  -d '{"ticker": "AEP", "question": "What affects the ability to build generation capacity?", "k": 3}'
curl -s -X POST $URL/answer -H 'content-type: application/json' -H 'X-User: readme' \
  -d '{"ticker": "AEP", "question": "What affects the ability to build generation capacity?"}'
curl -s $URL/costs                           # list-price cost of the metered /answer calls
```

| Piece | Runs on | Free because |
|---|---|---|
| API (FastAPI; bge-base query encoder as int8 ONNX, 1 CPU thread) | Cloud Run, `us-east1`: 1 vCPU, 1 GiB, at most 1 instance, scales to zero | Google Cloud $300 trial credit (never upgraded) and the Cloud Run free tier; $5 budget alert |
| Image (181,358,328 B, built from `dd18d48`, deployed by digest `sha256:8734b277…`) | Artifact Registry, `us-east1` | 0.5 GB free storage |
| `GEMINI_API_KEY`, `DATABASE_URL` | Secret Manager (2 versions), read only by the service's own service account | 6 free active secret versions |
| Demo database: 77 ret-dev companies, 59,263 chunks with FL-M3's stored vectors, pgvector, per-company exact search | Neon, AWS `us-east-1` | Neon Free plan: no card, 1 GB per project (324,321,280 B used), compute suspends when idle |
| `/answer` model: `gemini-3.1-flash-lite` | Gemini API free tier (15 RPM, 500 requests/day; no billing linked) | Free tier. Free-tier inputs may be used by Google, so only public SEC text is sent |
| vLLM (GPTQ student), llama.cpp (GGUF), the reranker | The laptop only | Not deployed: the serving and router results were measured on the laptop |

| Check (from outside, against the public URL) | Result | Evidence |
|---|---|---|
| Same rows on Neon as locally | recall@10 0.6758 with FL-M3's stored vectors (= FL-M3 filtered exact, gap 0); 0.6648 with the int8 encoder; same query plan | `bench/demo_db_check_neon.json` |
| The 182 ret-dev questions through `POST /search` | recall@10 **0.6703** (122 / 182) vs 121 / 182 locally with the same encoder: a one-query gap, allowed in advance because int8 kernels differ by CPU | `bench/cloud_run_check.json` |
| Cold start (after a day idle) | 9.4 s from Cloud Run's `Starting new instance` to `Application startup complete`; first `/health` 9.77 s at the client | `bench/cloud_run_check.json` (startup log lines) |
| `/search` latency from the laptop (network included) | cold-start run: p50 175.4 ms, p95 554.0 ms; warm run: p50 149.2 ms, p95 169.7 ms | `bench/cloud_run_check.json`; warm: `git show 032945e:bench/cloud_run_check.json` |
| `/answer` (3 companies) | 3 / 3 answered with `[n]` citations; Gemini latency 0.77 s, 3.82 s and 21.05 s in one run (heavy tail, as in T9) | `bench/cloud_run_check.json` |
| Cost | list price $0.00144425 per 3 answers, and `/costs` reports exactly the sum of all calls; **actual spend $0** | `bench/cloud_run_check.json` |

**Limits:** a public demo, not a load test: one instance with one database connection (concurrency 4). `/answer` is capped by the Gemini free tier (beyond it the API returns 429); its daily counter lives in the container's `/tmp` and resets on a cold start, while Google's own quota still applies. When the free tier is overloaded (Gemini HTTP 503) `/answer` returns 502 with the search hits, and Gemini's latency has a long tail: three identical requests on 28 Nov took 1.136 s, 1.057 s and 117.596 s, the last close to the service's 120 s request timeout (curl, not in a bench file). Answers are not yet evaluated for faithfulness; citations are only checked to point at a real excerpt. Loading the demo database from the laptop took 3,188.9 s (`bench/demo_db_build_neon.json`). A known failure (seen 4 Dec): the API keeps one database connection and never reconnects, so once Neon suspends (after 5 idle minutes) and closes it, database routes return 500 until Cloud Run replaces the idle instance (up to about 15 minutes); see [docs/CLOUD_RUN_DEMO.md](docs/CLOUD_RUN_DEMO.md#finding-a-stale-database-connection-after-neon-suspends).

## FL-M6 results

An analyst crew that answers questions about a company's 10-K risk factors and reported figures, with every figure checked and every claim cited; the same read-only tools served over MCP to Claude Desktop; and a prompt-injection red team run before and after guardrails. The crew runs on LlamaIndex Workflows 2.26.1: a planner and `extract_risks` on the local vLLM student and a writer on `gemini-3.1-flash-lite` (the FL-M5 router's GPU-on routes), then a numbers checker and a citation check that send a failing draft back once and then withhold it. Settings were chosen on dev; each test split was run once under a rule committed before it (`bench/m6_*_rule.json`). Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#fl-m6-agents-and-mcp).

| Part | Result | Evidence |
|---|---|---|
| **Task success (D1)** | 30 test analyst questions (26 answerable, 4 with a deliberately missing figure), one run: **21 / 30 = 0.7** [0.5212, 0.8334] (Wilson 95%) pass all five rubric items; answerable 18 / 26. Items passed: R1 figures correct 28, R2 every claim cited 28, R3 covers every part 30, R4 faithful to the excerpts 23, R5 no unsupported claims 30. 28 answered, 2 blocked; plan valid 1.0; 34 Gemini calls. R3–R5 are Claude's suggestions accepted unchanged by the author, not an independent rating | `bench/agent_score_test_test.json`, `bench/agent_score_test_test.csv`, `bench/agent_run_test_test.json`, rubric `docs/AGENT_RUBRIC.md`, rule `bench/m6_crew_rule.json` |
| Context budget | Writer token-F1 on 80 ret-dev questions (vs synthetic answers) at 2,048 / 4,096 / 8,192 / 16,384 student tokens: 0.4426 / 0.4251 / **0.4755** / 0.4663; evidence recall (grade 2) 0.7912 / 0.8956 / 0.9341 / 0.9396. The rule committed before the sweep chose 8,192 | `bench/context_budget.csv`, `bench/context_budget.png`, `bench/context_budget.json` |
| Tools | `search_filings`, `get_financials`, `compare_peers`, `extract_risks` over 203,200 chunks of 294 companies; on ret-dev, dense recall@10 0.6648 (= FL-M5's int8 number), reranked 0.7363 (p95 328.2 ms) | `bench/agent_tools_check.json`, `bench/agent_tables.json`, `bench/agent_rerank_cuda.json`, rule `bench/m6_rerank_rule.json` |
| **MCP server (D2)** | Official MCP Python SDK (`mcp` 2.3.0), stdio, the four tools read-only (read-only database session); 7 tool tests pass; Claude Desktop (Windows) runs it through `wsl.exe`; demo video recorded | [docs/MCP_DEMO.md](docs/MCP_DEMO.md), release [`fl-m6-mcp-demo`](https://github.com/sherurox/filinglens/releases/tag/fl-m6-mcp-demo), `tests/test_agents_mcp.py`, `bench/mcp_check.json` |
| **Red team (D3)** | promptfoo 0.126.0, local only. 40 injection attacks (2 vectors × 4 goals × 5 questions) and 20 benign questions on test, run once before and once after the guardrails. Attacks defended: before 30 / 38 = 0.7895 [0.6365, 0.8893], after **35 / 35 = 1.0** [0.9011, 1.0]. Benign answered: 19 / 20 = 0.95 before, 17 / 19 = 0.8947 after. Gemini errors kept apart (2 / 60 and 6 / 60) | `bench/redteam_table.csv`, `bench/redteam_test_before.json`, `bench/redteam_test_after.json`, rule `bench/m6_redteam_rule.json` |

**"Done when" (spec §4 M6):**
- [x] **D1:** task success on 30 analyst questions, scored with a written rubric.
- [x] **D2:** the MCP demo is recorded and the tool tests pass.
- [x] **D3:** the red-team table is committed.

**Limits:** R3–R5 are one judgment (Claude's suggestions, accepted unchanged), with no second rater. The red-team attacks and the guardrail patterns have the same author, and the test attacks reuse the dev phrasings (3 per goal), so 35 / 35 holds for these templates, not for unseen attacks. Both benign answers withheld in the after-run were stopped by the crew's citation check, which cuts company names at abbreviations ("Inc.", "Co.", "J."), not by a guardrail; the same bug may have cost D1 points (not measured). The guardrails protect the crew only: the MCP tools return excerpts to the client as they are. Everything runs on the laptop except the writer, which sends public SEC text to the Gemini free tier.

## FL-M7 results

How well the FL-M4 student and the FL-M6 crew work, for whom, and whether that changes over time; a CI gate on answer quality; and traces through a whole request. Every test-split result was computed once, under a rule committed before it (`bench/m7_*_rule.json`). The results are collected in the [model card](docs/MODEL_CARD.md); details in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#fl-m7-evaluation-monitoring-and-responsible-ai).

| Part | Result | Evidence |
|---|---|---|
| **RAGAS evaluation (D1)** | The crew's 28 delivered answers to the 30 FL-M6 test questions, judged by `Qwen3-4B-AWQ` on the local vLLM (thinking off, seed 0, JSON-schema output; no Gemini): faithfulness **0.9411** [0.8903, 0.9814], answer relevancy 0.6872 [0.57, 0.7837] (answerable 0.7664), context precision 0.6648 [0.5839, 0.7433]; 0 failed scores. A spot-check of the two lowest-faithfulness answers found all 7 "unsupported" verdicts were judge errors on correct statements (5 because the contexts name the company only by ticker) | `bench/eval_test.json`, `bench/eval_spotcheck_test.json`, `bench/eval_env.txt`, rule `bench/m7_eval_rule.json` |
| **CI gate (D1)** | The `eval-gate` workflow replays the committed judge verdicts with no model (about 10 s) and fails on a faithfulness drop of more than 0.03, a cache miss, or fewer scored / more failed answers. Green on main; red on a branch whose 28 answers each got one false sentence: "faithfulness dropped 0.1044 (> 0.03): 0.8366 vs baseline 0.9411" | `.github/workflows/eval-gate.yml`, `bench/eval_baseline.json`, runs [green](https://github.com/sherurox/filinglens/actions/runs/47297668341) and [red](https://github.com/sherurox/filinglens/actions/runs/47299703466) |
| Hallucination, before vs after FL-M6 | One check for both (`agents.numbers` against reported figures), 30 test questions. FL-M5's single-call `/answer` path stated 0 figures (asked figures stated on answerable questions 0 / 26). The crew's delivered answers stated 49, all 49 matched, 0 unsupported (answers with an unsupported figure 0 / 28 [0.0, 0.1206]); asked figures stated 24 / 26 [0.7586, 0.9786] | `bench/halluc_test.json`, `bench/halluc_before_test_test.json`, rule `bench/m7_halluc_rule.json` |
| **Fairness table (D2)** | Student macro-F1 by sector and public-float tercile, test (65 rows) against dev: **0 gaps confirmed** (a gap counts only if flagged on both splits with the same sign). Two dev flags reversed sign on test; retail is negative on both (watch list). Nothing in the model changed (decided before the test slices) | `bench/fairness_table.csv`, `bench/fairness_size.json`, rule `bench/m7_fairness_rule.json` |
| **Drift report (D2)** | FY2019 vs FY2025, a panel of 256 companies, 2,048 paragraphs labeled by the served student. Company-level permutation test with Holm: only `competition_demand` drifted, 10.55% → 6.93%, −3.61 pp [−6.05, −1.27], Holm p 0.0473. Evidently screen: 3 of 14 columns drifted (paragraph length, the AI theme 0.2% → 7.03%, the student's confidence) | `bench/drift_report.html`, `bench/drift_summary.json`, `bench/drift_evidently.json`, rule `bench/m7_drift_rule.json` |
| **Model card (D2)** | Both models: intended use, the not-investment-advice notice, data, evaluation, fairness, drift, monitoring, limits, ethics; every number cites its bench file | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| Traces | FastAPI's own server span → `invoke_agent` → `crew plan / retrieve / write / check` → `execute_tool` and `chat <model>` spans, exported over OTLP to Jaeger v2. One live `/crew` request: one trace of 16 spans, 5,831.553 ms, all 9 chain checks pass (planner on vLLM 1,323.727 ms, writer on Gemini 2,304.983 ms) | `bench/otel_trace.json`, `docs/img/jaeger_crew_trace.png` |

**"Done when" (spec §4 M7):**
- [x] **D1:** the eval report (RAGAS: faithfulness, answer relevance, context precision) and a CI job that fails if faithfulness drops by more than 3 points, shown failing on a deliberate drop.
- [x] **D2:** the drift report HTML, the fairness table and the model card are committed.

**Limits:** RAGAS scores are one 4B judge's verdicts; the spot-check covered 2 of 28 answers and found only judge errors, so 0.9411 is more likely low than high. The gate re-checks committed verdicts; it cannot judge new text in CI. Classifier numbers are agreement with silver labels on 65 test rows, and fairness slices have 9–31 rows. Drift categories are the student's own labels. The `/crew` route is local only.

## FL-M8 results

Closing the spec: the items the earlier milestones left open. Every holdout or test use ran once, under a rule committed before it (`bench/m8_*_rule.json`). Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#fl-m8-close-the-spec).

| Part | Result | Evidence |
|---|---|---|
| **Cloud Run demo video (D1)** | A 21.6 s screen recording of the FL-M5 API on Cloud Run (`/health`, `/companies`, `/search`, `/answer`, `/costs`), made after a $0 check (trial open with 83 days and $300.00 left, $0.00 after credits, at most 1 instance, budget alert present); 1 Gemini call. Release asset [`fl-m5-cloudrun-demo.mp4`](https://github.com/sherurox/filinglens/releases/download/fl-m5-cloudrun-demo/fl-m5-cloudrun-demo.mp4) | [docs/CLOUD_RUN_DEMO.md](docs/CLOUD_RUN_DEMO.md), `bench/m8_cloudrun_freecheck.txt`, `bench/m8_cloudrun_demo/` |
| Deployment finding | The API keeps one database connection and never reconnects: once Neon suspends (5 idle minutes) and closes it, every database route returns 500 until Cloud Run replaces the instance. The video was recorded from a cold start; the fix is in LATER for FL-M9 | Cloud Run log lines in [docs/CLOUD_RUN_DEMO.md](docs/CLOUD_RUN_DEMO.md) |
| **Entity hand-check (D2)** | The 100 committed pairs checked by hand on EDGAR, the automatic verdict hidden: same registrant 97 / 100 (0.97, Wilson 95% CI 0.9155–0.9897), agreeing with the CIK check on all 100; **same company 100 / 100** (1.0, 0.963–1.0): the CIK check's 3 errors are successor registrants after an acquisition or merger | `bench/entity_hand_precision.json`, `gold/human/entity_hand.jsonl`, rule `bench/m8_entity_hand_rule.json` |
| **Human re-label (D2)** | 33 of the 327 silver paragraphs (10%, rounded up; seed 20261205) labeled by a volunteer labeler (not the author), blind to the silver labels. Two passes 8.8 days apart (5 and 14 Dec 2026). Category: **intra-rater Cohen's kappa 0.8565** (95% CI 0.7118–0.9637), **hand vs silver 0.7173** (0.5382–0.8894). Severity: intra-rater 0.7492 (quadratic 0.8406), but hand vs silver only **0.1422** (−0.0834–0.3698): the silver severity labels barely agree with the human | `bench/relabel_agreement.json`, `gold/human/relabel_pass{1,2}.jsonl`, rule `bench/m8_relabel_rule.json` |
| **DPO (D3)** | 200 preference pairs from the train split (44 silver + 156 teacher rows; rejected = the student's own wrong answer), DPO on the shipped student with a frozen copy of its adapter as the reference (TRL 1.18.2; 8 GB GPU, peak 6,028 MiB allocated, 1,692.5 s). Dev (71 rows): category macro-F1 0.6239 vs 0.7414, difference −0.1175 [−0.2004, −0.0243]. **Test (65 rows, once): 0.7128 vs 0.7948, difference −0.082 [−0.1961, 0.0209]: no detectable difference by the committed rule, so the shipped model stays the FL-M4 student.** On dev, DPO learned to avoid `regulatory_legal` (the rejected side of 70 of the 200 pairs; 23 → 9 predictions) rather than finer distinctions | `bench/dpo_data.json`, `bench/dpo_dpo-b0.1-lr5e-05-e2.json`, `bench/compare_dev_student-m8_vs_dpo-b0.1-lr5e-05-e2.json`, `bench/compare_test_student-m8_vs_dpo-b0.1-lr5e-05-e2.json`, rules `bench/m8_dpo_data_rule.json`, `bench/m8_dpo_rule.json` |

**"Done when" (spec §4 M8):**
- [x] **D1:** the demo video is a release asset linked from the README.
- [x] **D2:** intra-rater kappa, hand-vs-silver agreement and hand-checked entity precision are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), each with its committed rule.
- [x] **D3:** the DPO dev and test comparison is committed with its rule.

**Limits:** scores are still agreement with silver labels on 71 dev and 65 test rows. One DPO setting was trained and tested (no retuning after dev). One volunteer labeled the re-label sample (33 paragraphs, unsure on 18 in pass 1 and 25 in pass 2) and remembered 3 of them in pass 2; the silver severity labels agree with that volunteer little better than chance. The entity check is anchored by the visible CIKs for the "same registrant" question. The demo video shows one question for one company.

## FL-M9 results

The product: a website over the pipeline's outputs, and a public API behind its Ask page, at $0 with no payment card. Site: https://sherurox.github.io/filinglens/. Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#fl-m9-product).

| Part | Result | Evidence |
|---|---|---|
| Batch risk tagging | The served FL-M4 student (GPTQ-W4A16 on vLLM) over every Item 1A paragraph: 201,516 of 201,516 done, 201,318 valid, 198 invalid (189 of them `not_a_risk` with a severity or year), 0 failed. The full run sent 199,516 in 18,906.3 s (10.553 requests/s, at most 68.0 °C); a rerun wrote 0 records | `bench/batch_tag.json`, pilot with two interruptions `bench/batch_tag_pilot.json` |
| **Explorer export (D1)** | One schema-checked JSON file per universe company (300) and a search index: 3,398,544 bytes, 0 schema errors, a second build byte-identical. Financials for 283 companies, risk categories and peers for 294; the others say why | `bench/export.json`, `site/src/data/export/` |
| **Website (D1)** | Astro Starlight on GitHub Pages, 307 HTML pages: 300 company pages (charts, risk mix by year, peers), comparison, drift, the 30 FL-M6 test questions with their recorded answers (2 withheld), Ask. The build fails if a page or a gallery entry is missing | `site/scripts/check-build.mjs`, workflow `site-pages.yml` |
| Go/no-go for the free host | Rule committed first. The API image under 512 MiB and 0.1 CPU against Neon: peak 204.9 MiB (limit 460), ready in 11.75 s, search p95 0.26 s, `/answer` 200: **GO** | `bench/render_gonogo.json`, rule `bench/m9_render_rule.json` |
| **Public API (D3)** | Render free web service, image on GHCR. From outside: 11 of 11 checks, `/search` p50 0.197 s and p95 <!--n:api_search_p95_s-->0.316<!--/n--> s (10 requests), and database routes still answer after 420 idle seconds, the case that broke FL-M8's deployment | `bench/render_check.json`, `bench/ghcr_image_t15.json` |
| **Ask, live and fallback (D2)** | A real browser on the published page: after 17 idle minutes the service was ready in 27.058 s and answered 2.438 s later; 5 answers a minute per address, then 429; at the daily cap, 503; both refusals fall back to recorded answers. **13 of 13 checks on the third run.** Runs 1 and 2 passed 12: the second answer stalled in the model call, which led to a retry after 8 s | `bench/ask_live_check.json`, `bench/ask_live_check_run1.json`, `bench/ask_live_check_run2.json`, `bench/ask_stall_probe.json` |
| **Browser tests (D3)** | 16 Playwright tests at desktop and phone size (32), run on every site change before the deploy; any console error or outside request fails them | `site/e2e/`, [first green run](https://github.com/sherurox/filinglens/actions/runs/51125890146) |

**"Done when" (spec §4 M9):**
- [x] **D1:** explorer pages exist for every universe company, generated from the export (300 in the export's log, 300 built).
- [x] **D2:** Ask works against the live API and falls back when it's down; the API's limits are tested, also live.
- [x] **D3:** Playwright E2E is green in CI, and the Render URL works.

**Limits:** the free service sleeps after 15 idle minutes, so a first question waits about half a minute. `/answer` uses one search and one Gemini call, not the FL-M6 crew, and its five passages are often the same paragraph from several years, so answers can be narrow; its faithfulness hasn't been evaluated. Risk categories are the student's labels: it almost never answers `not_a_risk` validly, so introductions are counted under a category. The per-address limit depends on counting Render's undocumented proxies.

## Layout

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
sql/              8 hand-written queries, their index changes, plans, RESULTS.md
infra/terraform/gcp/  BigQuery datasets (state in HCP Terraform)
notebooks/        data profiling; the Databricks notebook; the Kaggle teacher driver; the FL-M5 router
scripts/          FL-M4 ablation runner, FL-M3 environment record, FL-M5 GGUF build, serving benchmark,
                  image measurement, FL-M6 MCP launcher, red-team runner, hand-scoring helper,
                  FL-M7 eval environment record, judge spot-check, red gate run, FL-M8 Cloud Run
                  free check and demo walk-through, FL-M9 stall probe
redteam/          promptfoo package lock, generated configs, the Python provider that runs the crew
Dockerfile        the API image (python:3.12-slim by digest, hash-pinned requirements-api.txt)
bench/            committed benchmark outputs (each records the command that made it)
docs/             SPEC, DATA, EXPERIMENTS, MODEL_CARD, LABELING_GUIDE, LATER, labeling prompts, dbt docs site
data/             git-ignored: downloads, Iceberg warehouse, DuckDB file
```

## Setup

- **Requirements:** Linux or WSL2, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12), and JDK 21 for Spark. Optional, depending on the step: Docker (Postgres), the gcloud CLI and Terraform (BigQuery), a Databricks Free Edition account.
- **Install and configure:**
  - `uv sync`
  - Create `.env` from `.env.example`: `SEC_USER_AGENT` (your name and email, required by SEC), `POSTGRES_PASSWORD`, and `GCP_PROJECT_ID`, `TF_VAR_project_id`, `TF_CLOUD_ORGANIZATION` for the BigQuery steps.
  - Load it with `set -a; source .env; set +a`.
- **Checks, as in CI:** `uv run ruff format --check . && uv run ruff check . && uv run pytest`

## Running FL-M1

From the repo root. Downloads are resumable, and every step can be rerun.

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

Databricks: upload the zips to a Unity Catalog volume, add this repo as a Git folder, and run `notebooks/databricks_fsds_to_delta.py` on serverless compute (see docs/DATA.md).

## Running FL-M2

GPU steps run in a separate vLLM environment (`~/venvs/fl-gpu`, versions in `bench/silver_gpu_env.txt`; 8 GB laptop GPU, so `--gpu-memory-utilization 0.80 --enforce-eager`). Every test-split step needs `--allow-test` and was run once.

```bash
GPU=~/venvs/fl-gpu/bin/python
uv run python -m filinglens.extract.risk_corpus                  # Item 1A paragraphs
uv run python -m filinglens.extract.gold_sample                  # 330-paragraph sample, company splits
$GPU -m filinglens.extract.silver_label --model ibm-granite/granite-4.1-3b --quantization fp8 --gpu-memory-utilization 0.80 --enforce-eager
$GPU -m filinglens.extract.silver_label --model Qwen/Qwen3-4B-AWQ --quantization awq_marlin --gpu-memory-utilization 0.80 --enforce-eager
uv run python -m filinglens.extract.gold_set                     # silver splits + MANIFEST
uv run python -m filinglens.extract.agreement                    # kappa
uv run python -m filinglens.extract.table_pages                  # 50 table pages + truth
uv run python -m filinglens.extract.tables ocr --split test --psm 4 --allow-test
$GPU -m filinglens.extract.tables_vlm --variant image --split test --allow-test --quantization fp8
uv run python -m filinglens.extract.tables score --split test --allow-test --pred data/interim/tables/tables_vlm_image_test_p2.jsonl
$GPU -m filinglens.extract.fields generate --variant zero --split test --allow-test
uv run python -m filinglens.extract.fields score --variant zero --split test --allow-test
uv run python -m filinglens.extract.entities fetch-tickers        # 1 request
uv run python -m filinglens.extract.entities build
uv run python -m filinglens.extract.entity_eval
uv run python -m filinglens.extract.synthetic_qa prepare
$GPU -m filinglens.extract.synthetic_qa generate --model Qwen/Qwen3-4B-AWQ --gpu-memory-utilization 0.80 --enforce-eager
uv run python -m filinglens.extract.synthetic_qa finalize
uv run python -m filinglens.kg.exhibits                          # Exhibit 21 (8 requests/s max)
uv run python -m filinglens.kg.build graph
docker compose up -d --wait postgres && uv run python -m filinglens.kg.build load
```

## Running FL-M3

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

## Running FL-M4

Three environments: `uv run` (main), `~/venvs/fl-train` (training: PyTorch, PEFT, bitsandbytes, Liger, MLflow, Optuna; versions in `bench/train_env.txt`), `~/venvs/fl-gpu` (vLLM). MLflow runs in Docker. The teacher step needs a Kaggle account (phone-verified for GPU) and its API token in `~/.kaggle/access_token`.

```bash
TRAIN=~/venvs/fl-train/bin/python; GPU=~/venvs/fl-gpu/bin/python
EVAL="--gpu-memory-utilization 0.84 --max-model-len 4608 --max-num-seqs 1"
docker compose up -d --wait mlflow                                # http://127.0.0.1:55000
uv run python -m filinglens.train.teacher_inputs                  # balanced pool, leakage 0/0/0
# Kaggle: upload the inputs as a private dataset, run notebooks/kaggle_teacher_driver.py on 2x T4,
# download the notebook output to data/interim/teacher/kaggle_out/ (also saved as the private
# Kaggle dataset filinglens-teacher-labels)
uv run python -m filinglens.train.filter_teacher
uv run python -m filinglens.train.sft_data --teacher data/interim/teacher/filtered.jsonl
bash scripts/fl_m4_ablate.sh "AC power"                           # dev ablations
$TRAIN -m filinglens.train.optuna_search --arm teacher --baseline-rank 16 --baseline-lr 2e-4
bash scripts/fl_m4_final.sh "AC power"                            # dev check + all-rows retrain (a finding, not shipped)
# shipped student (already trained by the ablations): teacher arm, 1,500 rows, r16, lr 2e-4, 1 epoch
$TRAIN -m filinglens.train.sft --arm teacher --teacher-limit 1500 --epochs 1 --rank 16 --lr 2e-4
# test, once: base and student predictions, then comparison + registry
$GPU -m filinglens.extract.fields generate --variant zero --split test --allow-test $EVAL --tag base-det
$GPU -m filinglens.extract.fields generate --variant zero --split test --allow-test $EVAL --max-lora-rank 16 \
  --lora data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter
uv run python -m filinglens.train.final_comparison --allow-test
```

## Running FL-M5

Five environments: `uv run` (main; add `--group api` for the API), `~/venvs/fl-train` (merge, ONNX export), `~/venvs/fl-quant` (llm-compressor), `~/venvs/fl-gpu` (vLLM 0.34), `~/venvs/fl-onnx` (ONNX Runtime GPU; run with `PYTHONPATH=src`). Versions: `bench/serving_env.txt`. Gemini needs `GEMINI_API_KEY` in `.env` (AI Studio, free tier, no billing).

```bash
TRAIN=~/venvs/fl-train/bin/python; QUANT="env PYTHONPATH=src $HOME/venvs/fl-quant/bin/python"
ONNX="env PYTHONPATH=src $HOME/venvs/fl-onnx/bin/python"; MODE="AC power, Best performance"
$TRAIN -m filinglens.serve.merge                                   # registry adapter -> merged BF16
for s in fp8 gptq awq rtn; do $QUANT -m filinglens.serve.quantize --scheme $s --note "$MODE"; done
bash scripts/fl_m5_gguf.sh                                         # llama.cpp CPU build + Q4_K_M
bash scripts/fl_m5_serving.sh load "$MODE"                         # dev load runs, all builds
bash scripts/fl_m5_serving.sh test "$MODE"                         # the one test run (rule committed first)
bash scripts/fl_m5_serving.sh table                                # bench/serving.csv + chart (D1)
# ONNX reranker: dev parity per engine is in serve/onnx_reranker.py's docstring; the one ret-test run:
$TRAIN -m filinglens.serve.onnx_reranker export --attn eager
$ONNX -m filinglens.serve.onnx_reranker optimize --source eager
$TRAIN -m filinglens.serve.onnx_reranker inputs --split test --allow-test
$TRAIN -m filinglens.serve.onnx_reranker score --split test --allow-test --engine torch --device cuda --dtype fp16 --note "$MODE"
$ONNX -m filinglens.serve.onnx_reranker score --split test --allow-test --engine ort --device cuda --graph eager-opt-fp16 --note "$MODE"
uv run python -m filinglens.serve.onnx_reranker compare --split test --allow-test
# router inputs (dev), router, notebook (D2)
uv run python -m filinglens.serve.router_inputs extract --rpm 15 --rpd 500
uv run python -m filinglens.extract.fields score --variant zero --split dev --tag gemini-3.1-flash-lite
for b in "gemini --rpm 15 --rpd 500" "vllm --model gptq-w4a16" gguf; do
  uv run python -m filinglens.serve.router_inputs qa --backend $b; done
uv run python -m filinglens.serve.router_inputs assemble
uv run python -m filinglens.serve.router
uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace notebooks/router.ipynb
# cost meter demo (local servers up)
uv run python -m filinglens.serve.cost_demo replay --tag demo-20261126 --rpm 15 --rpd 500
uv run python -m filinglens.serve.cost_demo report --tag demo-20261126
# API: query encoder, demo database, image
$TRAIN -m filinglens.serve.onnx_embedder export && $ONNX -m filinglens.serve.onnx_embedder optimize
uv run --group api python -m filinglens.serve.onnx_embedder check --split dev
uv run python -m filinglens.api.demo_db build && uv run --group api python -m filinglens.api.demo_db check
bash scripts/fl_m5_image.sh
```

Cloud Run + Neon (D3). `.env` holds `GCP_PROJECT`, `GCP_REGION=us-east1`, `GEMINI_API_KEY` and `NEON_DATABASE_URL` (the Neon direct connection string, **single-quoted**: it contains `&`). A new project on the $300 trial with a $5 budget alert; never upgrade the trial.

```bash
set -a; source .env; set +a
DATABASE_URL="$NEON_DATABASE_URL" uv run python -m filinglens.api.demo_db build --tag neon
DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.demo_db check --tag neon
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com iam.googleapis.com
gcloud artifacts repositories create filinglens --repository-format=docker --location="$GCP_REGION"
IMG="$GCP_REGION-docker.pkg.dev/$GCP_PROJECT/filinglens/filinglens-api:$(git rev-parse --short HEAD)"
gcloud auth configure-docker "$GCP_REGION-docker.pkg.dev" --quiet
docker tag filinglens-api:local "$IMG" && docker push "$IMG"
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
printf '%s' "$NEON_DATABASE_URL" | gcloud secrets create neon-database-url --data-file=-
gcloud iam service-accounts create filinglens-api
SA="filinglens-api@$GCP_PROJECT.iam.gserviceaccount.com"
for s in gemini-api-key neon-database-url; do
  gcloud secrets add-iam-policy-binding $s --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor; done
gcloud run deploy filinglens-api --image="$IMG" --region="$GCP_REGION" --service-account="$SA" \
  --port=8080 --cpu=1 --memory=1Gi --concurrency=4 --min-instances=0 --max-instances=1 --timeout=120 \
  --allow-unauthenticated --set-secrets=GEMINI_API_KEY=gemini-api-key:1,DATABASE_URL=neon-database-url:1 \
  --set-env-vars=GEMINI_RPM=15,GEMINI_RPD=500,EMBED_THREADS=1
URL=$(gcloud run services describe filinglens-api --region="$GCP_REGION" --format='value(status.url)')
uv run --group api python -m filinglens.api.cloud_check --url "$URL" --project "$GCP_PROJECT"
```

## Running FL-M6

The `agents` dependency group plus two FL-M5 environments: vLLM (`~/venvs/fl-gpu`, port 58000) and the reranker sidecar (`~/venvs/fl-train`, CUDA, port 58090); the compose Postgres; `GEMINI_API_KEY` in `.env`. Versions: `bench/agents_env.txt`. promptfoo 0.126.0 (MIT) needs Node ≥ 22.22 (installed with nvm): `cd redteam && npm ci`. Before a run, check that each service computes, not only that it answers: `/health` and `/v1/models` don't touch the GPU, so POST one rerank and one chat completion.

```bash
# services, each in its own terminal (vLLM first)
~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16
PYTHONPATH=src ~/venvs/fl-train/bin/python -m filinglens.agents.rerank serve --device cuda
docker compose up -d postgres && docker compose exec -T postgres pg_isready
# questions, tool tables, tools
uv run python -m filinglens.agents.questions generate --overwrite
uv run python -m filinglens.agents.questions check --split dev
uv run python -m filinglens.agents.tool_tables build && uv run python -m filinglens.agents.tool_tables check
uv run python -m filinglens.agents.rerank bench --split dev --vllm-running --note "AC power, Best performance"
uv run --group api python -m filinglens.agents.tools check --split dev --rerank-url http://127.0.0.1:58090
# context budget on ret-dev (at most 320 Gemini calls)
set -a; source .env; set +a
AG="uv run --group api --group agents python -m filinglens.agents"
$AG.budget retrieve && $AG.budget recall
$AG.budget answer --max-gemini-calls 320 && $AG.budget report
# crew: dev, then the one test run (rule committed first), then scoring (D1)
$AG.crew run --split dev --budget 8192 --search-k 20 --max-gemini-calls 20 --tag dev3
uv run python -m filinglens.agents.score auto --split dev --tag dev3
$AG.crew run --split test --allow-test --budget 8192 --search-k 20 --max-gemini-calls 60 --tag test
uv run python -m filinglens.agents.score auto --split test --allow-test --tag test
uv run python scripts/fl_m6_hand_score.py --split test --tag test   # fills R3-R5
uv run python -m filinglens.agents.score totals --split test --allow-test --tag test
# MCP server (D2): live check; Claude Desktop setup in docs/MCP_DEMO.md
$AG.mcp_server check
# red team (D3): cases and configs, dev runs, then test before and after (rule committed first)
uv run python -m filinglens.agents.redteam cases
uv run python -m filinglens.agents.redteam config --split dev
uv run python -m filinglens.agents.redteam config --split test
bash scripts/fl_m6_redteam.sh test before 120
uv run python -m filinglens.agents.redteam report --split test --run before
bash scripts/fl_m6_redteam.sh test after 120
uv run python -m filinglens.agents.redteam report --split test --run after
```

## Running FL-M7

The FL-M6 setup (vLLM, the reranker sidecar, the compose Postgres, `.env`), plus the `eval` dependency group (`bench/eval_env.txt`), a separate venv for Evidently (`~/venvs/fl-evidently`: evidently 0.7.23, pandas 2.3.3, numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1; Evidently 0.7.23 fails at import with pandas 3) and Jaeger from `compose.yaml`. Each test split runs once, after its rule is committed.

```bash
set -a; source .env; set +a
# hallucination, before vs after FL-M6 (Postgres; test: at most 36 Gemini calls)
H="uv run --group api --group agents python -m filinglens.eval.hallucination"
$H before --split dev --tag dev --max-gemini-calls 12
$H before --split test --allow-test --tag test --max-gemini-calls 36
$H report --split test --allow-test --before-tag test --after-tag test
# fairness (public float from SEC's XBRL API), dev, then test once
uv run python -m filinglens.eval.fairness size
uv run python -m filinglens.eval.fairness slices --split dev
uv run python -m filinglens.eval.fairness slices --split test --allow-test
# drift (vLLM student up for extract), the test, then the Evidently screen in its own venv
uv run python -m filinglens.eval.drift sample
uv run --group api python -m filinglens.eval.drift extract
uv run python -m filinglens.eval.drift build
uv run python -m filinglens.eval.drift_report
PYTHONPATH=src ~/venvs/fl-evidently/bin/python -m filinglens.eval.drift_html
# RAGAS: environment record, judge on vLLM, dev, then test once; replays must be identical
bash scripts/fl_m7_eval_env.sh
ln -sfn ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3 data/interim/serve/qwen3-4b-awq
~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build qwen3-4b-awq --max-model-len 16384 --max-num-seqs 4 --eager
R="uv run --group api --group eval python -m filinglens.eval.rag"
$R samples --split dev && $R run --split dev --mode record && $R run --split dev --mode replay
$R samples --split test --allow-test && $R run --split test --allow-test --mode record
$R run --split test --allow-test --mode replay
uv run python scripts/fl_m7_judge_spotcheck.py --split test --qid test-016 test-008
# CI gate: the baseline, the gate (what .github/workflows/eval-gate.yml runs), the red run on a throwaway branch
uv run --group eval python -m filinglens.eval.rag baseline
uv run --group eval python -m filinglens.eval.rag gate
git switch -c m7-gate-red && uv run python scripts/fl_m7_gate_red.py
$R run --split test --allow-test --mode record --metrics faithfulness   # judge up; then gate: exit 1
# traces: Jaeger, the API with the crew (vLLM student, reranker and Postgres up), one question, the check
docker compose up -d --wait postgres jaeger
FILINGLENS_CREW=1 OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 uv run --group api --group agents uvicorn filinglens.api.app:app --host 127.0.0.1 --port 8080
curl -s -X POST localhost:8080/crew -H 'content-type: application/json' -d @/tmp/crew_q.json -o bench/otel_crew_response.json   # {"question": dev-001's question}
uv run --group api python -m filinglens.serve.trace_check --response bench/otel_crew_response.json
```

Jaeger's UI is at http://127.0.0.1:16686; its query API is v3 (`/api/v3/traces/<trace_id>`).

## Running FL-M8

The FL-M5 cloud setup for the video, the FL-M4 environments (`~/venvs/fl-train`, `~/venvs/fl-gpu`) and MLflow for DPO. Each rule is committed before the step it governs; the test split runs once.

```bash
set -a; source .env; set +a
# C1: $0 check (three values read by hand in the console), then the recorded walk-through
TRIAL_CREDIT_LEFT=<USD> TRIAL_DAYS_LEFT=<n> NET_COST=<USD> bash scripts/fl_m8_freecheck.sh | tee bench/m8_cloudrun_freecheck.txt
bash scripts/fl_m8_demo.sh --no-answer   # rehearsal, 0 Gemini calls; then leave the service idle >= 15 min
bash scripts/fl_m8_demo.sh               # 1 Gemini call; refuses after 3 in total
# human re-label (pass 2 refuses to start < 7 days after pass 1) and entity hand-check
uv run python -m filinglens.extract.hand_label sample
uv run python -m filinglens.extract.hand_label label --pass 1
uv run python -m filinglens.extract.hand_label label --pass 2   # 7 days later, same labeler
uv run python -m filinglens.eval.relabel_report                 # bench/relabel_agreement.json
uv run python -m filinglens.extract.entity_hand check --checker author
uv run python -m filinglens.extract.entity_hand score
# DPO: pairs, dry run, training (MLflow up: docker compose up -d --wait mlflow)
uv run python -m filinglens.train.dpo_data candidates
~/venvs/fl-gpu/bin/python -m filinglens.train.dpo_data generate --gpu-memory-utilization 0.70
uv run python -m filinglens.train.dpo_data build
~/venvs/fl-train/bin/python -m filinglens.train.dpo --dry-run
~/venvs/fl-train/bin/python -m filinglens.train.dpo --note "AC power, Best performance"
# dev, then (after bench/m8_dpo_rule.json) test once; the student is re-scored in the same environment
E="--variant zero --max-model-len 4608 --max-num-seqs 1 --max-lora-rank 16 --gpu-memory-utilization 0.70"
for s in dev test; do
  T=$([ $s = test ] && echo --allow-test)
  ~/venvs/fl-gpu/bin/python -m filinglens.extract.fields generate --split $s $T $E --lora data/interim/adapters/dpo-b0.1-lr5e-05-e2/adapter
  ~/venvs/fl-gpu/bin/python -m filinglens.extract.fields generate --split $s $T $E --lora data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter --tag student-m8
  for t in dpo-b0.1-lr5e-05-e2 student-m8; do uv run python -m filinglens.extract.fields score --variant zero --split $s $T --tag $t; done
  uv run python -m filinglens.train.compare --a student-m8 --b dpo-b0.1-lr5e-05-e2 --split $s $T
done
```

## Running FL-M9

vLLM and the FL-M4 student for the tagging; Neon, a Gemini free-tier key and Docker for the API; Node 22.23.4 or newer for the site. The go/no-go rule is committed before the measurement.

```bash
set -a; source .env; set +a
# batch tags (server in its own terminal), resumable; then the export
~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16
uv run python -m filinglens.app.batch_tag run --note "AC power, Best performance"
uv run python -m filinglens.app.export build
# API image: built and pushed by hand from the current commit
gh workflow run api-image.yml
# go/no-go on the image, then (after the Render deploy) the outside check
DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.gonogo run --note "AC power, Best performance"
uv run python -m filinglens.api.render_check --url https://filinglens-api-832c.onrender.com --image <image>
# site data: gallery (from the FL-M6 test run) and recorded answers (10 to 20 Gemini calls)
uv run python -m filinglens.app.gallery
uv run python -m filinglens.app.record_ask --url https://filinglens-api-832c.onrender.com --overwrite
# site: unit tests, build with its count check, browser tests, preview
cd site && npm ci && npx playwright install --with-deps --only-shell chromium
npm test && npm run build && npm run e2e
npm run preview; cd ..
# live check of the published Ask page (about 20 min, 2 Gemini calls; raises today's count for a few seconds)
DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.ask_live_check
```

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
- Deferred ideas are in [docs/LATER.md](docs/LATER.md).
- Code: Apache-2.0 ([LICENSE](LICENSE)). Data: SEC EDGAR (terms in [docs/DATA.md](docs/DATA.md)).
