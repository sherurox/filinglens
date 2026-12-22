# Reproduce

Three levels: check the numbers in minutes, build this website, or run the whole pipeline.

## 1. Check the published numbers

This needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. It needs no GPU, no account and no keys.

```bash
git clone https://github.com/sherurox/filinglens && cd filinglens
# every marked number in the documents against its measurement file
PYTHONPATH=src python3 -m filinglens.bench.numbers check README.md SECURITY.md docs/*.md docs/*/*.md
# the evaluation of the crew's answers, replayed from the recorded verdicts
RAGAS_DO_NOT_TRACK=true uv run --locked --group eval python -m filinglens.eval.rag gate
# the tests (Java 21 for the three Spark tests; others skip what isn't installed)
uv run --locked pytest
```

This proves that the documents agree with the measurement files, and that the evaluation follows from the recorded verdicts. It doesn't repeat the measurements themselves.

## 2. Build the website

Node 22.23.4 or newer. The company data is in the repository.

```bash
cd site && npm ci && npx playwright install --with-deps --only-shell chromium
npm test && npm run build && npm run e2e
npm run preview
```

## 3. Run the pipeline

Each milestone page ends with its commands. They build on each other, so run them in this order:

| Step | Needs, besides the [setup](../README.md#setup) |
|---|---|
| [M1: Data](milestones/m1-data-foundation.md#reproduce) | About 15 GB for the downloads and 20 GB for the extracted files, Java 21; BigQuery and Databricks are optional |
| [M2: Labels](milestones/m2-labels-and-extraction.md#reproduce) | A GPU with 8 GB |
| [M4: Fine-tuning](milestones/m4-fine-tuning.md#reproduce) | The same GPU, and a Kaggle account for the teacher |
| [M3: Retrieval](milestones/m3-retrieval.md#reproduce) | The same GPU, Docker |
| [M5: Serving](milestones/m5-serving.md#reproduce) | The same GPU, a free Gemini key; the cloud steps are optional |
| [M6: Agents](milestones/m6-agents-and-mcp.md#reproduce) | Everything from M5, running at the same time |
| [M7: Evaluation](milestones/m7-evaluation.md#reproduce) | Everything from M6 |
| [M8: Human checks](milestones/m8-human-checks.md#reproduce) | A person, twice, a week apart |
| [M9: Product](milestones/m9-product.md#reproduce) | The model from M4; the public API is optional |

## What won't come out the same

- **Speed and memory** depend on the machine. The original is a laptop with an RTX 5070 (8 GB) and a Ryzen 9 8940HX, under WSL2.
- **Answers from the hosted model** change from run to run, and Google can change or retire the model.
- **Batched decoding** can flip a close call between two labels. The comparisons in M4 and M8 therefore answer one request at a time.
- **SEC data** grows: new filings arrive and old ones are amended.
- **Human labels** can't be repeated by the same person without memory of the first time.

The test splits were each used once, under a rule committed beforehand ([decision 0005](adr/0005-rules-before-test.md)). Running a test step again is fine as a check, but not as a basis for a new choice.
