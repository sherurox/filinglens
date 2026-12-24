# M7: Evaluation and monitoring

Measure how well the model and the crew work, for which companies, and whether that changes over time.

## What

- An automatic evaluation of the crew's answers with RAGAS, judged by a local model.
- A CI gate that stops a change if the answers become less faithful.
- A check for invented figures, a comparison across sectors and company sizes, and a drift test between 2019 and 2025.
- Traces that follow one request through the whole system, and a [model card](../MODEL_CARD.md).

## Why

A score from one afternoon says little about tomorrow. The gate turns it into a rule. To need no model in CI, it replays the judge's recorded verdicts: fast, free and the same every time. The cost is that new answers have to be judged on the laptop first.

## Results

**The crew's <!--n:eval_scored-->28<!--/n--> delivered answers:**

| Measure | Score |
|---|---|
| Faithfulness: is each statement supported by the text it was given? | <!--n:eval_faithfulness-->0.9411<!--/n--> (95% interval <!--n:eval_faithfulness_low-->0.8903<!--/n--> to <!--n:eval_faithfulness_high-->0.9814<!--/n-->) |
| Relevance to the question, where the filing has the answer | <!--n:eval_relevancy_answerable-->0.7664<!--/n--> |
| Share of useful passages, weighted by rank | <!--n:eval_precision-->0.6648<!--/n--> |

**The gate works in both directions.** It passes on `main`. On a test branch where every answer got one false sentence, it [failed as it should](https://github.com/sherurox/filinglens/actions/runs/47299703466).

**No invented figures.** The crew stated <!--n:figures_stated-->49<!--/n--> figures, and all <!--n:figures_matched-->49<!--/n--> match the table they are checked against. One of them was still wrong, because the table was ([what happened](m6-agents-and-mcp.md#a-wrong-figure-that-passed)). The simpler path from M5 stated <!--n:figures_before-->0<!--/n--> figures: it didn't invent any, but it also didn't give the figures that were asked for.

**Sectors and sizes.** A gap counts only if it shows up in the same direction on both the development and the test set. None did. The test groups have 9 to 31 paragraphs, so real gaps could be missed.

**Drift, 2019 to 2025,** over <!--n:drift_companies-->256<!--/n--> companies and <!--n:drift_rows-->2,048<!--/n--> paragraphs. One of eleven categories changed after correcting for eleven tests: competition and demand, from <!--n:drift_competition_2019-->10.55%<!--/n--> to <!--n:drift_competition_2025-->6.93%<!--/n--> of paragraphs (corrected p = <!--n:drift_competition_p-->0.0473<!--/n-->).

**One traced request** produced <!--n:trace_spans-->16<!--/n--> connected spans, from the API call to the hosted model.

## Limits

- One small model is the judge. The two answers it scored lowest were checked by hand, and all seven of its objections were wrong. The other 26 weren't checked.
- The gate can only compare verdicts that were recorded. It can't judge new text.
- Labels are silver ([M2](m2-labels-and-extraction.md)), and the drift test uses the model's own labels. A change in the category may partly be a change in labeling.
- "Not detected" doesn't mean "not there".

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup).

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
