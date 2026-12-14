# Later

Ideas that came up during the build but are not in docs/SPEC.md. They stay here until a spec change pulls them in.

| Added | Idea | Why not now | Came up in |
|---|---|---|---|
| 2026-11-16 | Secret scanning (gitleaks pre-commit hook) | Not in the FilingLens spec; `.gitignore` + `.env.example` cover M1 | FL-M1 T1 (.gitignore) |
| 2026-11-16 | Version the raw data (DVC) instead of re-downloading | `data/` is fully re-downloadable from SEC; DVC adds tooling and storage | FL-M1 T1 (.gitignore) |
| 2026-11-16 | Upgrade to Spark 4.2 | No Iceberg Spark 4.2 runtime yet (Iceberg 1.12 supports up to Spark 4.1.3) | FL-M1 env check |
| 2026-11-16 | Cache older submissions pages too (rerun made 307 requests for them) | Spec check "re-run downloads 0" passes; costs about 40 s per rerun | FL-M1 T4 rerun |
| 2026-11-16 | Try dbt v2 (Fusion engine) | dbt Core v1.12 works with dbt-duckdb, dbt-bigquery and Dagster today; v2 reads v1 manifests, so moving later is cheap | FL-M1 T7 |
| 2026-11-17 | Segment-level facts (segments / coregistrant not null) | Spec asks for company financials; 57.5M segment rows would multiply the marts | FL-M1 T8 |
| 2026-11-17 | Fiscal-year mapping in dim_period (per company fiscal year end) | Calendar periods are comparable across companies; fiscal mapping needs per-company rules | FL-M1 T8 |
| 2026-11-17 | Include 40-F / 20-F filers (IFRS taxonomy) in the marts | Universe company BNS files 40-F/6-K only; IFRS tags don't map 1:1 to US GAAP tags | FL-M1 T8 |
| 2026-11-17 | terraform fmt/validate (and tflint) in CI | Planned for SS-M6 (platform milestone); M1 has 2 resources | FL-M1 T9 |
| 2026-11-17 | dbt model contracts (enforced column data types) on staging and marts | Would have failed the BigQuery `stg_fsds__tags` view at build time when `tag` resolved to the whole row (a STRUCT); tests check values, not types | FL-M1 T10 |
| 2026-11-17 | Check why 84 companies first report OperatingLeaseRightOfUseAsset in 2018 (and 3 in 2017) | Earlier than most ASC 842 effective dates: adoption-date balances or early adopters? Not verified | FL-M1 T12 |
| 2026-11-17 | Revenue concept mapping beyond a tag priority list | Banks/insurers use other tags; a tag switch between years can look like a decline (sql/ 02, 05–08) | FL-M1 T12 |
| 2026-11-17 | Ratio benchmark: time the Numba kernel alone vs the end-to-end call | At 1M rows NumPy (0.032678 s) beat Numba (0.043817 s) end to end; check whether building the output DataFrame dominates | FL-M1 T13 |
| 2026-11-17 | Incremental Spark: per-quarter staging table with dynamic partition overwrite, dedupe moved downstream | Today a backfill of any quarter range rebuilds all Iceberg tables (183.4 s) | FL-M1 T14 |
| 2026-11-17 | Dagster: DynamicPartitionsDefinition + a sensor for newly published FSDS quarters | The partition list is fixed at 2018q1–2026q3 | FL-M1 T14 |
| 2026-11-17 | Dagster `backfill_policy` is beta (1.13); fallback is per-partition runs with a concurrency limit of 1 for the SEC pool | Keeps SEC's 10 req/s safe if the beta API changes | FL-M1 T14 |
| 2026-11-17 | Risk-factor sections in annual-report-style 10-Ks (GE, C, NEM, FDX before FY2021): bare "RISK FACTORS" heading with no item heading after it | 4 companies; each needs its own end rule; 300-paragraph gold sample doesn't need them | FL-M2 T1 |
| 2026-11-17 | Fetch Exhibit 13 (annual report) for filers that incorporate Item 1A by reference (BNY, USB, WFC) | New downloads; the text isn't in the 10-K document | FL-M2 T1 |
| 2026-11-19 | Date-aware entity resolution (a name resolves to the CIK that was filing at the mention's date; predecessor/successor CIK links) | Most D4 errors are successor registrants with the same name; names alone can't separate them | FL-M2 T16 |
| 2026-11-19 | Keep SEC state tags (`/PA`, `/OH`) as a tie-breaker when both names carry one | Moves 1–2 eval matches; precision-only change, not needed for D4 | FL-M2 T16 |
| 2026-11-19 | Freeze evaluation sets by ID (table pages, silver test rows) so later parser fixes recompute values but never change membership | The "—%" fix redrew all 50 table pages; acceptable once, but every later fix would do it again | FL-M2 T10 |
| 2026-11-19 | Hand-check the 65 silver test rows (or a sample) to turn the test split into real gold | User decision 19 Nov 2026: fully automated labels; needed before any claim of correctness rather than agreement | FL-M2 T5 |
| 2026-11-19 | M4 ablation "gold only" has no gold data: rename to "silver only" or drop (needs a spec change) | **Resolved in FL-M4:** renamed "silver only" (EXPERIMENTS.md, FL-M4 deviations) | FL-M2 T5 |
| 2026-11-19 | Person identity by SEC reporting-owner CIK (Forms 3/4) instead of first + last name | Namesakes merge today; needs new downloads per company | FL-M2 T15 |
| 2026-11-19 | Signatures given by an attorney-in-fact ("*" next to directors' names), and titles that keep a name prefix | SO lists 1 signer; WEC titles start with the name; counts are still right | FL-M2 T15 |
| 2026-11-19 | Exhibit 21 history (every year, not the latest only) and OCR for the 1 PDF exhibit | A snapshot is enough for the graph; 8× the requests | FL-M2 T15 |
| 2026-11-19 | Synthetic Q&A with sampling (temperature > 0) and per-type quotas | Greedy gives few cause (37) and mitigation (16) questions | FL-M2 T14 |
| 2026-11-20 | Train with `not_a_risk` teacher rows (`sft_data.py --keep-not-a-risk`) so the student can reject non-risk text | All eval rows are risks, so the class can only cost points on this eval | FL-M4 T7 |
| 2026-11-20 | Rename `gradient_checkpointing_kwargs` → `activation_checkpointing_kwargs` in `prepare_model_for_kbit_training` | PEFT deprecation warning (removed in PEFT 1.2); the new name exists in the installed version | FL-M4 T8 |
| 2026-11-21 | Calibrate the teacher's confidence (temperature scaling on a labeled slice) before filtering by it | Greedy + long rule prompt makes confidence saturated (4,994 of 6,871 ≥ 0.9999); no human labels to calibrate against | FL-M4 T6 |
| 2026-11-21 | Several seeds per setting | 71 dev rows already make most differences ties; GPU time | FL-M4 T10 |
| 2026-11-23 | A backfill command for runs that finished with `mlflow_synced: false` (replay `steps.jsonl`, log the adapter, close the run) | Not needed so far: the outage test synced at the end; everything stays in `steps.jsonl` and `bench/` | FL-M4 T10 |
| 2026-11-23 | Find out why Docker Desktop stopped the MLflow container on 22 Nov (Docker Desktop logs) and set it to start at sign-in | Training no longer depends on MLflow staying up | FL-M4 T10 |
| 2026-11-23 | Widen the Optuna learning-rate range above 5e-4 and search on longer runs (more rows / steps) | The best trial sat at the range edge after 50-step trials; no time before the milestone ended, and dev couldn't separate it from the default | FL-M4 T11 |
| 2026-11-23 | `scripts/fl_m4_final.sh`: Optuna trial records live in `data/interim/optuna/bench/` but `train.evaluate` reads `bench/` (copied by hand on 23 Nov); copy them in the script or pass `--bench` | Worked around by hand; not needed again in FL-M4 | FL-M4 T11 |
| 2026-11-24 | Score the teacher with the deterministic setting too (the 8B AWQ model on Kaggle with `--max-num-seqs 1`) | The teacher's dev and test predictions are batched; student and base are deterministic | FL-M4 T12 |
| 2026-11-24 | Counter the student drifting toward the teacher's errors with more data: mix silver rows, filter teacher rows that disagree with a second labeler, or stop on dev agreement | All-rows training lowered dev agreement (0.7414 → 0.6411) while teacher agreement rose (0.859 → 0.901) | FL-M4 final retrain |
| 2026-11-24 | Index Item 7 (MD&A) and the other 10-K items, not just Item 1A | The FL-M2 corpus has Item 1A only; decided at the FL-M3 start (`config.ITEM`) | FL-M3 T2 |
| 2026-11-24 | Human relevance judgments on a sample of ret-test queries | All grades are automatic (text overlap); needed before claiming usefulness rather than finding the source paragraph | FL-M3 T3 |
| 2026-11-24 | Filter by fiscal year too, parsed from the question | Company + year exact recall@10 0.8846 vs 0.6758 company only on dev, but grade-1 chunks from other years are relevant by definition and the year must be parsed | FL-M3 T4b |
| 2026-11-24 | Filter-aware ANN for FAISS: one index (or exact scan) per company, or exact search below a size threshold | FAISS HNSW with a selector starved (47 of 100); the A/B uses exact FAISS Flat; the serving store is chosen in M6 | FL-M3 T7 |
| 2026-11-24 | Store benchmark under concurrent queries, with memory per store and update cost | The spec asks for recall@10 and p95 on 100 queries; one query at a time on one laptop | FL-M3 T7 |
| 2026-11-24 | Rerank depth sweep (e.g. 20 / 50 / 100) on dev | Depth fixed at 50; dev recall@50 0.8626 is the ceiling | FL-M3 T8 |
| 2026-11-24 | Chunk budget that leaves room for the longest question (or score head and tail of long chunks) | 152 of 9,100 dev and 1,241 of 56,850 test pairs truncated at 512 tokens | FL-M3 T8 |
| 2026-11-24 | A/B breakdown by question batch (175 FL-M2 vs 962 T10a test queries), labelled exploratory | Not registered before the test run; test gain (+0.0888) above dev (+0.0512) | FL-M3 T10 |
| 2026-11-24 | Record the rule file's commit SHA inside `bench/ab_test.json` | Today the rule's content is copied in and `git diff --quiet 15b4381 -- bench/ab_rule.json` checks it | FL-M3 T10 |
| 2026-11-24 | Peers: paired test of combined vs text only (McNemar or paired bootstrap) and precision@5 | Not in the spec and not registered; 44 vs 42 hits of 49 | FL-M3 T11 |
| 2026-11-24 | Peers: compare ratios only on the features both companies have, or impute by sector | 41% of companies lack liabilities / equity and 13 have no ratios; the median fill makes them look alike | FL-M3 T11 |
| 2026-11-24 | Peers: hit-rate at 3- and 2-digit SIC as a sensitivity check, labelled exploratory | The 80% rule chose 4 digits with a small margin (0.8197) | FL-M3 T11 |
| 2026-11-24 | Save each filing's status (and paragraph count) in `bench/risk_corpus.json` | 9 filings counted as Item 1A found kept no paragraph, so FL-M2's 2,207 / 295 and FL-M3's 2,198 / 294 differ, and the 9 can't be named from the bench file | FL-M3 T12 |
| 2026-11-25 | Bigger or domain-matched calibration set for AWQ (the 32 gold-train rows × 2,048 tokens were shared by AWQ and GPTQ) | On dev AWQ (0.6256) scored about the same as the uncalibrated RTN control (0.6202); test showed no detected difference from BF16 | FL-M5 T3 |
| 2026-11-26 | Repeat the router's Gemini measurements on several days and times | One measurement per class on one day; short-Q&A p95 was 20.3861 s in T9 and 5.18 s in the T11 replay | FL-M5 T9, T11 |
| 2026-11-26 | Measure long-synthesis latency and quality on Gemini (not only context eligibility) | The router only needed eligibility: local builds serve 4,608 tokens, the class needs 16,384 | FL-M5 T9 |
| 2026-11-26 | Measure CPU package power during llama.cpp runs instead of the 75 W upper bound | No power reading for the CPU in WSL; the estimate only affects GGUF's tiny electricity cost | FL-M5 T9 |
| 2026-11-26 | `diagnose_infeasible`: try pairs of constraint rows, not only single rows | Single rows explained both infeasible cases here (`gemini_rpd`) | FL-M5 T10 |
| 2026-11-26 | NDCG@10 on dev for the int8 query encoder, and per-channel int8 quantization | The rule checked recall@10 only (drop 0.0055); int8 keeps FL-M3's exact top 10 on just 12 of 182 queries (fp32: 145) | FL-M5 T12 |
| 2026-11-26 | Drop near-duplicate excerpts (the same risk in several fiscal years) from `/answer`'s top 5 | Building context is the agent milestone's job (M6) | FL-M5 T12 |
| 2026-11-26 | A connection pool for the API | One instance at concurrency 4 shares one connection behind a lock | FL-M5 T12 |
| 2026-11-27 | Evaluate `/answer` for faithfulness (does each cited excerpt support its sentence?) | Evaluation is a later milestone; today citations are only checked to point at a real excerpt | FL-M5 T12, T13 |
| 2026-11-28 | A Gemini client timeout below Cloud Run's 120 s request timeout (return 502 with the hits), and one retry on HTTP 503 | Needs a new image and deploy; seen on 28 Nov: one 503 and one 117.6 s call | FL-M5 T13 |
| 2026-11-27 | Keep the Gemini daily counter outside the container (it lives in `/tmp` and resets on a cold start) | Google's own free-tier quota still applies, and there is at most one instance | FL-M5 T13 |
| 2026-11-27 | Test why the Neon load ran at ~67 KB/s (load from inside us-east1, or several COPY streams) | The demo database is loaded once (3,188.9 s); a round-trip-bound COPY fits the numbers but was not tested | FL-M5 T13 |
| 2026-11-27 | Script the Cloud Run deploy (Cloud Build or Terraform) instead of the README's gcloud commands | Deployed once by hand on a trial project that ends about 25 Feb 2027 | FL-M5 T13 |
| 2026-11-28 | Planner companies as an enum of the universe's tickers instead of a regex pattern | The pattern cut ATLASSIAN to ATLASSI on dev (dev-008) and the fallback plan recovered; test plans were all valid | FL-M6 T8, T9 |
| 2026-11-29 | Sentence-level diff for "how did this risk change" questions (the near-copy fold may hide sentences added in the later year) | R4 failed on 4 of the 8 change questions on test; changing the context builder after the test run would need a new test set | FL-M6 T10 |
| 2026-11-29 | Deduplicate repeated figure lines in the writer's context | Came up in the T10 review; not built before the test run | FL-M6 T10 |
| 2026-11-29 | Fail the check when an answer's `[n]` points to no excerpt (dangling citation) | Came up in the T10 review; R2 checks that cited URLs were retrieved, not that every `[n]` resolves | FL-M6 T10 |
| 2026-11-29 | A second rater for R3–R5 | R3–R5 are Claude's suggestions accepted unchanged by the author | FL-M6 T10 |
| 2026-11-29 | Peer recommender: restrict to the same industry (SIC) before ranking | DAL's top three were UAL, UPS and Boeing (text and ratio similarity, FL-M3) | FL-M6 T12 |
| 2026-11-29 | Abbreviation-aware sentence splitter in the citation check ("Inc.", "Co.", "Corp.", initials) | Withheld two benign red-team answers (test-015, test-017); both result sets are final | FL-M6 T14 |
| 2026-11-29 | Crew preflight that checks Postgres and runs one real rerank and one real chat completion; a reranker `/health` that runs a tiny scoring step | Three unused test attempts: a crashed GPU looked healthy, and Postgres wasn't checked | FL-M6 T14 |
| 2026-11-29 | Cap Gemini HTTP requests per run (retries included), not only writer calls | The quota file counted 106 and 112 requests where the cap counted 81 and 68 calls | FL-M6 T14 |
| 2026-11-29 | Unseen attacks: phrasings by another author or generated, and injections through MCP tool results | The after-rate holds for the templates; the MCP tools return excerpts unscrubbed | FL-M6 T14 |
| 2026-11-29 | More gold rows per fairness slice, and `competition_demand` boundary examples, evaluated on a new split | Slices have 9–31 test rows; two dev flags reversed sign on test; the student is final and test is used once | FL-M7 T4 |
| 2026-11-29 | Gold labels on a FY2025 paragraph sample; embedding drift on the bge vectors | Drift categories are the student's own labels, and `competition_demand` (the one drifted category) is its most-confused one | FL-M7 T5–T6 |
| 2026-11-29 | Evidently method names: keep the "(normed)" suffix when parsing | Cosmetic, in `bench/drift_evidently.json` only | FL-M7 T6 |
| 2026-12-04 | Company names, not only tickers, in the excerpt and figure headers; figure lines also in rounded form | The RAGAS judge rejected correct statements about "Micron" (contexts say "MU") and a revenue figure rounded from the raw value; the test split is judged once | FL-M7 T8 |
| 2026-12-04 | A stronger or second judge, and a human-rated sample to calibrate the RAGAS scores | One 4B judge; the spot-check covered 2 of 28 answers | FL-M7 T8 |
| 2026-12-04 | AnswerRelevancy at RAGAS's strictness 3, with a different seed per generation | With one fixed seed the three generations were identical; strictness 1 was used | FL-M7 T8 |
| 2026-12-04 | Run the retriever's searches concurrently | In the traced request, four `search_filings` calls ran one after another (357–646 ms each) | FL-M7 T11 |
| 2026-12-04 | Strip or validate the incoming `traceparent` at a public edge | FastAPI joins any caller's trace; harmless on a local-only route | FL-M7 T10 |
| 2026-12-04 | FastAPI's request metrics with a meter provider (OTLP or Prometheus) | FL-M7 needed traces only; FastAPI's metrics and logs are off | FL-M7 T10 |
| 2026-12-04 | Export the red gate run's log before GitHub's log retention removes it | The evidence is a GitHub Actions run; its failure message is quoted in docs/EXPERIMENTS.md | FL-M7 T9 |
| 2026-12-04 | A permanent free demo as a Gradio Space on Hugging Face (spec M5.7, optional) | Compute Spaces now need a paid plan (checked 4 Dec 2026; only static Spaces are free); the spec replaces it with FL-M9's static site on GitHub Pages + an API on Render free | FL-M8 T1 (spec copy) |
| 2026-12-04 | Reconnect after a dropped database connection in the API (retry once on psycopg `OperationalError` with a new connection, or a pool that checks connections before use) | The deployed FL-M5 image is shown as measured; a fix needs a new image. Seen 4 Dec: Neon closed the idle connection and every database route returned 500 until the instance was replaced. FL-M9's public API (Render + Neon) has the same shape and needs it | FL-M8 T3 |
| 2026-12-07 | DPO with class-balanced pairs (cap each rejected category), silver-only pairs, or a lower learning rate / β | FL-M8 trained and tested one setting by rule. On dev it shifted class frequencies (`regulatory_legal` 23 → 9 predictions), because 70 of the 200 rejected answers were `regulatory_legal`; test showed no detectable difference | FL-M8 T9 |
| 2026-12-07 | Save DPO training checkpoints every few steps and resume after a failure | Two 27-minute runs were lost to out-of-memory at step 47 of 50 before the allocator fix | FL-M8 T8 |
| 2026-12-07 | Rename `gradient_checkpointing(_kwargs)` to `activation_checkpointing(_kwargs)` in the training code | Deprecation warnings only (transformers 5.23, PEFT); behavior is unchanged | FL-M8 T8 |
| 2026-12-07 | Make the evaluation's vLLM memory setting robust to other programs on the GPU (start-up failed once at utilization 0.70: KV cache 0.38 GiB available, 0.49 GiB needed) | A retry with the same settings ran; outputs don't depend on the setting (65 / 65 test rows identical to FL-M4, scored at 0.84) | FL-M8 T9 |
| 2026-12-14 | A second human labeler on the same 33 paragraphs (inter-rater kappa), and a severity definition with worked examples (guide v1.1) before any severity score is used again | FL-M8 measured one volunteer: category is consistent and agrees with silver (0.7173), but silver severity agrees with the human at kappa 0.1422 | FL-M8 T11 |
