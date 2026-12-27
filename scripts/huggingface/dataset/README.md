---
pretty_name: FilingLens 10-K risk paragraphs
license: other
license_name: labels-apache-2.0-text-sec-edgar
license_link: LICENSE.md
language:
  - en
task_categories:
  - text-classification
size_categories:
  - 100K<n<1M
annotations_creators:
  - machine-generated
source_datasets:
  - original
tags:
  - finance
  - sec
  - 10-k
  - risk-factors
  - edgar
  - knowledge-distillation
configs:
  - config_name: all
    default: true
    data_files:
      - split: train
        path: all/train.parquet
  - config_name: teacher
    data_files:
      - split: train
        path: teacher/train.parquet
  - config_name: silver
    data_files:
      - split: train
        path: silver/train.parquet
      - split: validation
        path: silver/validation.parquet
      - split: test
        path: silver/test.parquet
---

# FilingLens 10-K risk paragraphs

201,516 paragraphs from the risk sections (Item 1A) of 2,198 annual reports by 294 large US companies, fiscal years 2018 to 2025. Each one is sorted into one of 11 risk categories and links to its filing.

It is the data behind [FilingLens](https://sherurox.github.io/filinglens/), an open-source explorer for these reports.

## Read this first

- **AI models wrote every label in this dataset.** No person checked them one by one. Treat them as silver labels: useful for exploring and training, not as the truth.
- **Not investment advice.** The categories sort what companies wrote about possible risks. They don't rate a company, and more risk paragraphs don't mean more risk.

## Load it

```python
from datasets import load_dataset

data = load_dataset("ShreyasKhandale/filinglens-10k-risk-paragraphs", split="train")
print(data[0]["company"], data[0]["period_year"], data[0]["category"])
```

## Three parts

| Part | Rows | Labeled by | Good for |
|---|---|---|---|
| `all` (default) | 201,516 | the [1.7B student](https://huggingface.co/ShreyasKhandale/filinglens-risk-student-qwen3-1.7b) | exploring risks by company, sector and year |
| `teacher` | 6,259 | Qwen3-8B, then filtered | training a small model |
| `silver` | 327 (train 191, validation 71, test 65) | Granite 4.1 3B, with a second opinion from Qwen3-4B | measuring agreement |

Load the others with `load_dataset("ShreyasKhandale/filinglens-10k-risk-paragraphs", "teacher")` or `"silver"`.

## How good are the labels?

- **`all`:** on the 65 test paragraphs, the student's agreement with the silver labels is 0.7948 macro-F1 (95% interval 0.632 to 0.869). The batch was labeled with a 4-bit version of the student; no difference between the two was detected on the test set (0.8081). 198 answers broke the labeling rules: their `category` is empty and `label_valid` is false.
- **`silver`:** the two labeling models agree on the category with a kappa of 0.697. A volunteer labeled 33 of the paragraphs without seeing the labels: kappa 0.7173 (95% interval 0.5382 to 0.8894) for the category. The volunteer's own answers aren't included here.
- **`severity`** (only in `teacher` and `silver`): **don't use it as a measure.** It barely agreed with the volunteer (kappa 0.1422). It is included because the student was trained on it.
- **`first_seen_year`:** never checked by a person.

The [experiments log](https://github.com/sherurox/filinglens/blob/main/docs/EXPERIMENTS.md) has every measurement, failed ones included.

## Columns

| Column | Parts | Meaning |
|---|---|---|
| `para_id` | every part | Accession number of the filing, and the paragraph's position in it |
| `company`, `ticker`, `cik`, `sector` | every part | The company. The sector is one of six groups based on its SIC code |
| `period_year` | every part | The calendar year in which the fiscal year ended |
| `report_date`, `n_words` | `all` | End date of the fiscal year; length in words |
| `filing_url` | every part | The filing on sec.gov |
| `heading`, `text` | every part | The nearest heading found by the parser (it can be a page header or empty), and the paragraph |
| `category` | every part | The risk category |
| `label_valid` | `all` | False if the model's answer broke the rules |
| `first_seen_year` | every part | The earliest year with the same risk at that company, as judged by the model. 2018 means 2018 or earlier |
| `company_split` | `all` | The company's split in the project. Use it to keep training and test companies apart |
| `severity`, `rationale` | `teacher`, `silver` | See above; the model's short reason |
| `confidence` | `teacher` | The teacher's probability for the category it chose |
| `trained_student_v1` | `teacher` | True for the 1,500 rows the published student was trained on |
| `second_labeler_category`, `labelers_agree` | `silver` | The second model's opinion |
| `user_message`, `answer_json` | `teacher` (`silver` has only the message) | The exact text for training. The system message is [`prompt.md`](https://huggingface.co/ShreyasKhandale/filinglens-risk-student-qwen3-1.7b/blob/main/prompt.md) in the model repository |

## Categories in `all`

| Category | Paragraphs |
|---|---|
| `regulatory_legal` | 54,745 |
| `strategy_corporate` | 25,915 |
| `financial_capital` | 25,666 |
| `operations_supply` | 19,850 |
| `competition_demand` | 19,737 |
| `macro_market` | 18,038 |
| `technology_cyber` | 12,939 |
| `geopolitical_international` | 7,672 |
| `climate_environment` | 7,136 |
| `health_pandemic` | 4,818 |
| `people` | 4,802 |

The rules for each category are in the [labeling guide](https://github.com/sherurox/filinglens/blob/main/docs/LABELING_GUIDE.md).

## How it was made

1. **Collect:** 2,258 original 10-K reports of 300 companies, 50 in each of six sectors, from SEC EDGAR.
2. **Split into paragraphs:** the risk section was found in 2,207 reports. Paragraphs with fewer than 30 words were left out, which leaves 2,198 reports.
3. **Label:** a small sample for testing (`silver`), 7,200 paragraphs by the larger model with a filter fixed in advance (`teacher`), then every paragraph by the student (`all`).

Companies in the test and validation splits were never used for training.

## Limits

- **Large companies:** the list follows the order of the SEC's ticker file, so it doesn't represent all US companies.
- **Gaps:** 60 of the 2,258 reports are missing: in 43 the risk section found was too short, in 8 none was found, and 9 had no paragraph of at least 30 words. Some companies therefore miss some years, and 6 of the 300 companies aren't in the data at all.
- **Not every paragraph is a risk.** The student was trained only on risks and rarely rejects one, so introductions and disclaimers are counted under a category.
- **Counts aren't severity.** Companies write longer or shorter risk sections for many reasons.
- **Names:** filings can mention executives and directors in their public roles.
- **Out of scope:** investment, credit, legal or compliance decisions.

## License and links

The labels are under Apache-2.0. The filing text comes from the companies' public reports on SEC EDGAR and isn't ours to license. Details: [LICENSE.md](LICENSE.md).

- **Explore it:** https://sherurox.github.io/filinglens/
- **Code and measurements:** https://github.com/sherurox/filinglens
- **Model:** https://huggingface.co/ShreyasKhandale/filinglens-risk-student-qwen3-1.7b

Made by Shreyas Khandale with AI assistance ([who wrote what](https://github.com/sherurox/filinglens/blob/main/PROVENANCE.md)). An independent project, not connected to other products named FilingLens, or to the SEC.
