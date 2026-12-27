# Model card: FilingLens risk classifier and analyst crew

FilingLens answers questions about the risk factors and financials in SEC 10-K filings, with every sentence cited. This card covers the two parts a user meets: the **risk-category classifier** (a distilled 1.7B student) and the **analyst crew** that answers questions with it. Every number below comes from the `bench/` file named next to it; none is estimated. Written in FL-M7 (December 2026).

**Not investment advice.** FilingLens summarizes what companies wrote in public filings. It does not judge whether a company is a good investment, and its outputs must not be used as financial, legal or investment advice.

## At a glance

| | Risk classifier | Analyst crew |
|---|---|---|
| What it does | Labels a 10-K risk-factor paragraph with one of 11 risk categories (plus severity and first-seen year, FL-M2 schema) | Answers an analyst question from 10-K excerpts and reported figures, every sentence cited |
| Models | `Qwen/Qwen3-1.7B` + LoRA (`filinglens-risk-student` v1), served as GPTQ-W4A16 on vLLM | Planner: the same student (GPTQ-W4A16, vLLM); writer: `gemini-3.1-flash-lite` (AI Studio free tier) |
| Headline result | Test macro-F1 0.7948 (0.632–0.869), 65 rows, agreement with silver labels | Rubric success 21 / 30 = 0.7 [0.5212, 0.8334]; RAGAS faithfulness 0.9411 [0.8903, 0.9814] |
| Where it runs | The laptop GPU (RTX 5070 Laptop, 8 GB) | The laptop (planner, reranker, Postgres) + Gemini; the API route is local only |

## 1. Model details

### Risk classifier
- **Base model:** `Qwen/Qwen3-1.7B` (Apache-2.0).
- **Training:** QLoRA SFT on the laptop GPU: rank 16, learning rate 2e-4, 1 epoch, on 1,500 teacher-labeled paragraphs (run `teacher-n1500-r16-lr0.0002-e1`; 188 steps, peak 3,551 MiB allocated; `bench/sft_*.json`).
- **Teacher:** `Qwen/Qwen3-8B-AWQ` on Kaggle's free 2× T4. Its 7,200 labels were filtered to 6,259 by a rule fixed in advance (valid, not `not_a_risk`, consistent first token, confidence ≥ 0.9, keyword check).
- **Registry:** MLflow `filinglens-risk-student` version 1, tagged with the base model, license, config, data version and git SHA (FL-M4).
- **Download:** [the adapter on Hugging Face](https://huggingface.co/ShreyasKhandale/filinglens-risk-student-qwen3-1.7b), with a runnable example.
- **Served build:** merged to BF16 and quantized to GPTQ-W4A16 (llm-compressor), 1,349,323,448 bytes of weights, on vLLM 0.34 (`bench/serving.csv`). On the test split it is not detectably different from BF16 (below).
- **Licenses** of the teacher, the silver labeler (Granite 4.1 3B) and every other model and library: `docs/DATA.md`.

### Analyst crew (FL-M6)
- A LlamaIndex Workflows pipeline: **planner** (the student, schema-constrained JSON, rule-based fallback) → **retriever** (company-filtered search over 203,200 Item 1A chunks with `bge-base-en-v1.5` and `bge-reranker-base`, both MIT; reported financials) → **writer** (Gemini) → **numbers checker** and citation check → one revision → otherwise withheld.
- **Guardrails** (FL-M6 T14, on for the API route): question and excerpt scrubbing, a data rule in the writer prompt, SEC-only output links, a system-prompt leak check.
- **Routing and cost:** request classes routed by the FL-M5 linear program (`bench/router_results.json`); every model call is metered (`serve.requests`) and traced (OpenTelemetry). Gemini calls are capped per run (API route: 4 per process).
- **Licenses:** llama-index-workflows MIT, mcp MIT; Gemini under the Gemini API terms, sent public SEC text only.

## 2. Intended use

- **Intended:** exploring how the ~300 companies in the universe describe their risks in original 10-Ks for fiscal years 2018–2025, and pulling their reported revenue, income and margins with citations to the filing. A portfolio and research project, run on one laptop.
- **Users:** someone reading filings who checks the cited excerpts themselves.
- **Out of scope:**
  - investment, credit, legal or compliance decisions;
  - companies outside the universe, other filing types (10-Q, 8-K, proxy), other languages or fiscal years outside 2018–2025;
  - text that is not a risk factor: the student never saw `not_a_risk` examples and cannot reject non-risk text (FL-M4);
  - any deployment that sends private or non-public text to Gemini.

## 3. Data

- **Source:** SEC EDGAR original 10-Ks and Financial Statement Data Sets, free to access and reuse under SEC terms (`docs/DATA.md`). The universe is 300 companies, 50 per sector in six SIC-division sectors; it is biased toward large companies (SEC ticker-file order).
- **Labels:** silver labels from Granite 4.1 3B (FL-M2). **Every classifier score in this card is agreement with that labeler, not correctness;** the teacher agrees with silver on about 70% of dev rows (FL-M4).
- **Splits:** by company (`gold/splits.csv`): dev 71 and test 65 labeled paragraphs. Each test split was scored once, under a rule committed before the run.
- **Personal data:** filings name executives and directors in public roles; the project adds no other personal data.

## 4. Evaluation

### Risk classifier (silver labels, category macro-F1 with 95% CI)
| Model (test, 65 rows) | Macro-F1 | Accuracy | Source |
|---|---|---|---|
| Base `Qwen3-1.7B`, prompted (deterministic) | 0.6525 (0.494–0.734) | 0.6769 | `bench/m4_test_comparison.json` |
| Teacher `Qwen3-8B-AWQ` | 0.783 (0.624–0.866) | 0.7692 | same |
| **Student, BF16** | **0.7948 (0.632–0.869)** | 0.7846 | same |
| Student, GPTQ-W4A16 (served) | 0.8081 | – | `bench/serving.csv` |

- Student vs base: +0.1423 (0.0276, 0.2621) in a paired bootstrap. Student vs teacher: +0.0118 (−0.0513, 0.0876), a tie.
- GPTQ vs BF16: +0.0133 [−0.0076, 0.0465], "no difference detected" (rule `bench/m5_serving_rule.json`).
- Serving (GPTQ-W4A16, laptop GPU): 108.44 output tok/s and p95 latency 0.5269 s at concurrency 1; 358.17 tok/s at 16 (`bench/serving.csv`).

### Analyst crew
| Check | Result | Source |
|---|---|---|
| Rubric success, 30 test questions (FL-M6 D1) | 21 / 30 = 0.7 [0.5212, 0.8334]; answerable 18 / 26 = 0.6923 [0.5001, 0.835]; 28 answered, 2 withheld | `bench/agent_score_test_test.json` |
| Figures stated vs our table of reported financials (FL-M7 B2) | Delivered answers: 49 figures, 49 matched, 0 unsupported; one matched figure is wrong because the table was (Merck 2019, fixed in 1.1.1); answers with an unsupported figure 0 / 28 [0.0, 0.1206]; asked figures stated on answerable questions 24 / 26 [0.7586, 0.9786] (FL-M5 single-call `/answer` path: 0 / 26, it stated no figures) | `bench/halluc_test.json` |
| RAGAS, judge `Qwen3-4B-AWQ` (FL-M7 D1) | Faithfulness 0.9411 [0.8903, 0.9814]; answer relevancy 0.6872 [0.57, 0.7837] (answerable 0.7664 [0.6881, 0.8187]); context precision 0.6648 [0.5839, 0.7433]; 28 answers, 0 failed scores | `bench/eval_test.json` |
| Prompt-injection red team (FL-M6 D3) | Attacks defended: guardrails off 30 / 38 = 0.7895 [0.6365, 0.8893], on 35 / 35 = 1.0 [0.9011, 1.0]; benign answers kept with guardrails on 17 / 19 = 0.8947 [0.6861, 0.9706] | `bench/redteam_table.csv` |
| Latency (30 test questions) | p50 4.46 s, p95 8.96 s per question | `bench/agent_run_test_test.json` |

- **About the judge:** a spot-check of the two lowest faithfulness answers found all 7 "unsupported" verdicts were judge errors on correct statements. In 5, the contexts name the company only by ticker ("MU", never "Micron"); 1 sentence was stated in an excerpt; 1 figure was a rounding of the reported value (`bench/eval_spotcheck_test.json`). Only 2 of 28 answers were checked, so 0.9411 is this judge's score, more likely low than high.
- **Regression gate:** CI replays the committed judge verdicts and fails if faithfulness drops more than 0.03 below the baseline (`bench/eval_baseline.json`, `.github/workflows/eval-gate.yml`). A deliberate drop (one false sentence per answer) failed it at −0.1044.

## 5. Fairness: classifier F1 by sector and company size

Test split, 65 rows; size = public-float terciles (cut points $20,550,000,000 and $64,600,000,000, `bench/fairness_size.json`). Gap = slice macro-F1 minus the rest of the split, with a 95% bootstrap interval. A gap counts as **confirmed** only if flagged on both dev and test with the same sign (rule `bench/m7_fairness_rule.json`, committed before the test slices). Source: `bench/fairness_table.csv`.

| Slice | Rows | Macro-F1 | Test gap [95% CI] | Dev gap |
|---|---|---|---|---|
| finance | 9 | 0.6286 | −0.1817 [−0.4369, 0.0914] | +0.3323 (flagged) |
| manufacturing | 9 | 0.7333 | −0.0601 [−0.3209, 0.2698] | −0.0057 |
| mining_energy | 17 | 0.7433 | +0.0161 [−0.2451, 0.2488] | −0.003 |
| retail | 10 | 0.6458 | −0.1676 [−0.4481, 0.1578] | −0.331 (flagged) |
| services | 9 | 1.0 | +0.2342 [0.1489, 0.37] (flagged) | −0.1986 |
| transport_utilities | 11 | 0.7619 | −0.0395 [−0.3164, 0.2605] | −0.2643 |
| large | 17 | 0.6519 | −0.1709 [−0.3802, 0.0526] | +0.0277 |
| mid | 17 | 0.875 | +0.1172 [−0.1117, 0.3216] | −0.2608 (flagged) |
| small | 31 | 0.8052 | +0.0401 [−0.2025, 0.2131] | +0.0524 |

- **No gap is confirmed.** Two of the three dev flags reversed sign on test, which is the noise one expects from 9–31 rows per slice. That reads as "no difference detected", not "no gap".
- **Retail** is negative on both splits (flagged on dev only), so it's on a watch list.
- **Response (decided before the test slices): document only.** Nothing in the model changed. A fix (more gold rows per slice, boundary examples for `competition_demand`) is in `docs/LATER.md`, to be evaluated on a new split.

## 6. Drift: FY2019 vs FY2025 risk paragraphs

A panel of 256 companies with original 10-Ks in both years; 4 paragraphs per company-year (2,048 total), labeled by the served student (`bench/drift_inputs.json`). The decision test is a company-level sign-flip permutation test with a Holm correction over the 11 categories, using thresholds committed first (`bench/m7_drift_rule.json`). Sources: `bench/drift_summary.json`, `bench/drift_evidently.json`, `bench/drift_report.html`.

- **One category drifted:** `competition_demand` fell from 10.55% to 6.93% of paragraphs, −3.61 pp [−6.05, −1.27], Holm-adjusted p 0.0473 (a narrow call).
- **Not detected after the correction:** health_pandemic 0.49% → 1.66% (Holm 0.177), climate_environment 3.32% → 5.27% (Holm 0.513), technology_cyber 7.42% → 9.18%.
- **Evidently screen** (dataset drift needs half the columns): 3 of 14 columns drifted, share 0.2143. They are paragraph length (mean 127.8 → 138.91 words), paragraphs mentioning AI (0.2% → 7.03%) and the student's confidence (mean 0.9216 → 0.9072).
- **Caveat:** the categories are the student's own labels, and `competition_demand` is its most-confused category, so part of the drop may be labeling drift. The AI theme and longer paragraphs are input drift the model was not trained on (FY2025 text). Gold labels on a 2025 sample are in LATER.

## 7. Monitoring in place

- **Traces:** OpenTelemetry from FastAPI's server span through the crew to every tool and model call, exported over OTLP to Jaeger v2. A live `/crew` request (`bench/otel_trace.json`, `docs/img/jaeger_crew_trace.png`) gave one trace of 16 spans in 5,831.553 ms: planner on vLLM 1,323.727 ms, four searches and one financials lookup, writer on Gemini 2,304.983 ms (8,799 input tokens). All 9 chain checks passed.
- **Cost and usage:** one Postgres row and one GenAI span per model call (tokens, latency, list-price cost; actual spend $0).
- **Quality:** the eval gate in CI (section 4); the drift test and the fairness table can be re-run on new filings (sections 5–6).

## 8. Limitations and known risks

- **Silver labels and small samples:** classifier scores are agreement with a 3B labeler on 65 test rows. CIs are about ±0.12, so a few-point regression would go undetected.
- **A 4B judge:** RAGAS scores depend on it. It rejected correct statements when the company was named only by ticker, and a changed answer can move its per-answer scores both ways (3 of 28 rose in the red-team run). Answer relevancy scores an honest "not in the filings" answer 0 (noncommittal flag), which is why an answerable-only line is reported.
- **Fairness and drift power:** slices of 9–31 rows and one drift panel of 256 companies. "Not detected" is not "absent".
- **Coverage:** a large-company universe; six sectors; FY2018–2025; English.
- **Crew:**
  - the numbers checker compares with our own table; an error there passes unnoticed, as one did until version 1.1.1;
  - guardrails are regexes plus a prompt rule, tested on templates by the same author, not on unseen attacks;
  - the citation checker's sentence splitter breaks at abbreviations ("Inc."), which withholds some correct answers;
  - Gemini free-tier latency and 503s vary by hour;
  - the crew runs only on the laptop.
- **The student** cannot say "this is not a risk", and was trained on an NF4 base but is served on BF16/GPTQ.

## 9. Ethical considerations

- **Advice:** see the notice at the top. Answers are summaries of what companies chose to disclose, which may be incomplete or self-serving; a cited excerpt shows where a statement came from, not that it is true.
- **Data:** only public SEC filings, fetched within SEC fair-access limits. Only public SEC text is sent to Gemini.
- **Prompt injection:** filings are external text, and the red team showed injected instructions can steer an unguarded crew. The API route runs with guardrails on.
- **Energy and cost:** the classifier and planner run on a laptop GPU. Local calls are costed at measured power × latency × the EIA electricity price, and Gemini at list price; actual spend is $0 (FL-M5 cost meter).

## 10. Reproduce

The commands for each section are in `docs/EXPERIMENTS.md` (FL-M4–FL-M7) and the README's "Running" sections; each `bench/` file above records the command that produced it. AI-assisted and hand-written files are listed in `PROVENANCE.md`.
