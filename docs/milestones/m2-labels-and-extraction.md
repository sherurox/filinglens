# M2: Labels, tables and extraction

Find the risk paragraphs, label a sample, and measure what a small model can do with a prompt alone.

## What

- A parser that finds the risk-factor section (Item 1A) and splits it into paragraphs.
- A labeled set of risk paragraphs: category, severity, and the year the risk first appears.
- Two ways to read a table from a page image: classic OCR and a small vision-language model.
- A resolver that matches company names to SEC identifiers, and a graph of companies, subsidiaries and people.

## Why

A model can only be judged against labels. The plan was to label by hand; the labels were instead written by a local open model that followed a guide committed beforehand. The project calls them **silver** labels and not gold, because a score against them measures agreement with that model, not correctness. [Decision 0003](../adr/0003-silver-labels.md) explains the choice.

## Results

| Part | Result |
|---|---|
| Risk paragraphs | <!--n:corpus_paragraphs-->201,516<!--/n-->, from <!--n:paragraph_filings-->2,198<!--/n--> of <!--n:corpus_all_filings-->2,258<!--/n--> filings. A risk section was found in <!--n:corpus_filings-->2,207<!--/n-->, but some have no paragraph of at least 30 words |
| Agreement between two labeling models, <!--n:kappa_models_pairs-->326<!--/n--> paragraphs (Cohen's kappa) | Category <!--n:kappa_models_category-->0.697<!--/n-->, first year <!--n:kappa_models_year-->0.781<!--/n-->, severity only <!--n:kappa_models_severity-->0.303<!--/n--> |
| Prompt alone, category macro-F1 on <!--n:m2_test_rows-->65<!--/n--> test paragraphs | <!--n:m2_baseline_f1-->0.6295<!--/n--> (95% interval <!--n:m2_baseline_f1_low-->0.474<!--/n--> to <!--n:m2_baseline_f1_high-->0.712<!--/n-->): the score [M4](m4-fine-tuning.md) had to beat |
| Company names matched to the right SEC number | <!--n:entity_cik_correct-->97<!--/n--> of 100 sampled matches |
| Question and answer pairs made for later milestones | <!--n:qa_pairs_kept-->550<!--/n--> kept of <!--n:qa_pairs_generated-->840<!--/n--> generated |
| Company graph | <!--n:kg_nodes-->47,612<!--/n--> nodes and <!--n:kg_edges-->47,757<!--/n--> edges; <!--n:kg_people_two-->203<!--/n--> people sign for two or more of the companies |

**OCR beat the vision model** on <!--n:tables_pages-->40<!--/n--> test pages with <!--n:tables_cells-->1,708<!--/n--> cells:

| Method | Cells right |
|---|---|
| Tesseract OCR | **<!--n:tables_ocr-->0.7254<!--/n-->** |
| Qwen3-VL-2B, page image | <!--n:tables_vlm-->0.5351<!--/n--> |
| Qwen3-VL-2B, page image and the OCR text | <!--n:tables_vlm_hint-->0.4619<!--/n--> |

The vision model read digits well but broke rows apart. Giving it the OCR text made it worse, because it copied the OCR's mistakes.

**What people added later.** In M8, one volunteer labeled a tenth of the set twice, at least a week apart. The two passes agree on category at kappa <!--n:kappa_hand_twice_category-->0.8565<!--/n-->. The first pass agrees with the silver labels at <!--n:kappa_hand_silver_category-->0.7173<!--/n--> on category, but at only <!--n:kappa_hand_silver_severity-->0.1422<!--/n--> on severity. The three name matches counted as wrong turned out to be the same companies under a new SEC registration: <!--n:entity_company_correct-->100<!--/n--> of 100 are the same company.

## Limits

- Every score for risk labels on this site is agreement with silver labels. (The table scores are not: their truth comes from the filing itself.)
- Severity carries little information. The two models disagree on it, and so do the volunteer and the silver labels, so no conclusion should rest on it.
- The test set is small, so its intervals are wide.
- The table pages were made from HTML. Scanned reports would be harder.
- The OCR settings were chosen on 10 pages, where OCR scored <!--n:tables_ocr_dev-->0.8684<!--/n-->. The test score is well below that.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup).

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
