---
license: apache-2.0
language:
  - en
base_model: Qwen/Qwen3-1.7B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
datasets:
  - ShreyasKhandale/filinglens-10k-risk-paragraphs
tags:
  - finance
  - sec
  - 10-k
  - risk-factors
  - text-classification
  - knowledge-distillation
  - lora
  - qlora
---

# FilingLens risk student (Qwen3-1.7B, LoRA)

A small model that reads one paragraph from the risk section (Item 1A) of a US company's 10-K report and sorts it into one of 11 risk categories. It is a LoRA adapter for [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), trained on labels written by a larger model, Qwen3-8B.

It labels the paragraphs behind [FilingLens](https://sherurox.github.io/filinglens/), an open-source explorer for the 10-K reports of 300 US companies.

## Read this first

- **The scores are agreement with silver labels, not accuracy against humans.** The test labels were written by an AI model (Granite 4.1 3B), and the test set has only 65 paragraphs.
- **Not investment advice.** The model sorts what companies wrote. It doesn't judge a company.

## Results

Category macro-F1 on 65 test paragraphs from companies that were not used for training:

| Model | Agreement with silver labels (macro-F1) | 95% interval |
|---|---|---|
| Qwen3-1.7B with the same prompt, not trained | 0.6525 | 0.494 to 0.734 |
| Teacher: Qwen3-8B (AWQ) | 0.783 | 0.624 to 0.866 |
| **This model** | **0.7948** | 0.632 to 0.869 |

- **Against the untrained model:** +0.1423 (95% interval 0.0276 to 0.2621).
- **Against its teacher:** no difference detected (+0.0118, interval -0.0513 to 0.0876). It doesn't beat the teacher.
- **How far to trust the silver labels:** a volunteer labeled 33 of the 327 silver paragraphs without seeing the labels. Agreement on the category was fairly good (Cohen's kappa 0.7173, interval 0.5382 to 0.8894). The student itself was never compared with human labels.

These numbers were measured with vLLM, one request at a time, with the answer forced into the JSON format. Source files: [test comparison](https://github.com/sherurox/filinglens/blob/main/bench/m4_test_comparison.json), [human check](https://github.com/sherurox/filinglens/blob/main/bench/relabel_agreement.json).

## Try it

```bash
pip install "transformers>=5" peft torch huggingface_hub
hf download ShreyasKhandale/filinglens-risk-student-qwen3-1.7b example.py --local-dir .
python example.py
```

[`example.py`](example.py) labels one invented paragraph. The first run downloads the base model (about 4 GB). It uses plain Transformers without forcing the JSON format, so an answer can differ from the measured setup.

The model needs the exact rules it was trained with ([`prompt.md`](prompt.md)) and the message format shown in `example.py`. Without them, expect worse answers.

## What it returns

```json
{"rationale": "...", "category": "macro_market", "severity": 2, "first_seen_year": 2024, "unsure": false}
```

| Field | Meaning | Use it? |
|---|---|---|
| `category` | One of the 11 categories below | Yes, within the limits |
| `first_seen_year` | The earliest year the company described the same risk. It needs the earlier paragraphs in the message | With care: never checked by a person |
| `severity` | 1 generic, 2 specific, 3 already happened | **No.** The silver severity labels barely agreed with the volunteer (kappa 0.1422) |
| `rationale`, `unsure` | Short reason, and a flag for doubt | For reading only |

Categories: `macro_market`, `competition_demand`, `regulatory_legal`, `technology_cyber`, `operations_supply`, `financial_capital`, `people`, `health_pandemic`, `climate_environment`, `geopolitical_international`, `strategy_corporate`.

## Training

- **Data:** the first 1,500 rows of the `teacher` part of the [dataset](https://huggingface.co/datasets/ShreyasKhandale/filinglens-10k-risk-paragraphs). Qwen3-8B labeled 7,200 paragraphs, and a filter fixed in advance kept 6,259.
- **Method:** QLoRA with a 4-bit base, rank 16, alpha 32, learning rate 2e-4, one epoch, 188 steps, on one 8 GB laptop GPU.
- **More data was not better:** trained on all 6,259 rows, the score on the development set fell from 0.7414 to 0.6411.
- **Rules before tests:** the settings were chosen on development data, and the test set was used once for this comparison.

Everything is recorded in the [experiments log](https://github.com/sherurox/filinglens/blob/main/docs/EXPERIMENTS.md).

## Limits

- **Small test:** with 65 paragraphs, a difference of a few points can't be seen.
- **It rarely says "this is not a risk".** It was trained only on risks, so introductions and disclaimers usually get a risk category anyway.
- **Large US companies only**, in six sectors, fiscal years 2018 to 2025, in English. Other filings, countries and languages weren't tested.
- **It inherits its teacher's mistakes.** No person corrected the training labels.
- **Out of scope:** investment, credit, legal or compliance decisions.

The full [model card](https://github.com/sherurox/filinglens/blob/main/docs/MODEL_CARD.md) also covers results by sector and company size, and drift over time.

## Files

| File | What it is |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | The adapter |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Tokenizer files saved with it |
| `prompt.md` | The labeling rules, used as the system message |
| `example.py` | A runnable example |

## License and links

The adapter is released under Apache-2.0, like its base model.

- **Try the product:** https://sherurox.github.io/filinglens/
- **Code and measurements:** https://github.com/sherurox/filinglens
- **Tech report:** https://sherurox.github.io/filinglens/tech-report/

Made by Shreyas Khandale with AI assistance ([who wrote what](https://github.com/sherurox/filinglens/blob/main/PROVENANCE.md)). An independent project, not connected to other products named FilingLens, or to Qwen, IBM or the SEC.
