# M5: Serving, routing and the first API

Serve the model faster, choose where each request goes, and put a small API online for $0.

## What

- The student in five formats: four on the GPU with vLLM, one on the CPU with llama.cpp.
- The reranker and the query encoder converted to ONNX.
- A router that sends each type of request to the cheapest place that is good enough, solved as a linear program.
- A cost meter, and an API on Cloud Run with a Postgres database on Neon.

## Why

On one laptop GPU, the number format decides both speed and memory. The router exists because "cheapest" and "good enough" pull in different directions, and because the free hosted model has a daily limit that all request types share. See [decision 0007](../adr/0007-gptq-on-vllm.md) for the format and [decision 0008](../adr/0008-router-as-linear-program.md) for the router.

## Results

**Five formats.** Tokens per second with 16 requests at once, the 95th percentile of the time for a single request, and category macro-F1 on the test set:

| Format | Tokens/s | Single request (s) | Test score |
|---|---|---|---|
| BF16 (not quantized) | <!--n:bf16_tokens_per_s_c16-->291.75<!--/n--> | <!--n:bf16_p95_c1-->0.9836<!--/n--> | <!--n:bf16_test_f1-->0.7948<!--/n--> |
| FP8 | **<!--n:fp8_tokens_per_s_c16-->412.96<!--/n-->** | <!--n:fp8_p95_c1-->0.6332<!--/n--> | <!--n:fp8_test_f1-->0.8011<!--/n--> |
| **GPTQ, 4 bits (ships)** | <!--n:gptq_tokens_per_s_c16-->358.17<!--/n--> | **<!--n:gptq_p95_c1-->0.5269<!--/n-->** | <!--n:gptq_test_f1-->0.8081<!--/n--> |
| AWQ, 4 bits | <!--n:awq_tokens_per_s_c16-->358.93<!--/n--> | <!--n:awq_p95_c1-->0.5444<!--/n--> | <!--n:awq_test_f1-->0.7456<!--/n--> |
| GGUF, 4 bits, on the CPU | <!--n:gguf_tokens_per_s_c16-->18.24<!--/n--> | <!--n:gguf_p95_c1-->4.8413<!--/n--> | <!--n:gguf_test_f1-->0.7641<!--/n--> |

No loss against BF16 was detected for any format. One request at a time is limited by memory speed, so small weights win; many at once are limited by computing, where FP8 wins.

**Router.** The linear program and a simple greedy rule got the same daily traffic of 750 requests:

| Situation | Linear program | Greedy rule |
|---|---|---|
| GPU on | <!--n:router_gpu_on_usd_per_day-->$0.230640<!--/n--> a day | the same |
| GPU off | <!--n:router_gpu_off_usd_per_day-->$0.403769<!--/n--> a day, everything routed | <!--n:greedy_unrouted_long-->50<!--/n--> requests left without a place |

The program doesn't find a cheaper price for the same routing. It finds a complete routing where the greedy rule uses up the shared daily limit too early.

**The other parts**

| Part | Result |
|---|---|
| Reranker in ONNX | NDCG@10 <!--n:onnx_ndcg-->0.5123<!--/n-->, against <!--n:ab_after-->0.5125<!--/n--> in PyTorch; median model time <!--n:onnx_p50_ms-->184.98<!--/n--> ms instead of <!--n:torch_p50_ms-->215.24<!--/n--> ms |
| Query encoder at 8 bits, one CPU thread | median <!--n:encoder_int8_p50_ms-->18.06<!--/n--> ms instead of <!--n:encoder_fp32_p50_ms-->54.47<!--/n--> ms; recall@10 <!--n:encoder_int8_recall-->0.2912<!--/n--> instead of <!--n:encoder_fp32_recall-->0.2967<!--/n--> |
| Cost meter | <!--n:meter_rows-->251<!--/n--> requests gave as many database rows and <!--n:meter_spans-->251<!--/n--> trace spans |
| API image | <!--n:image_bytes-->181,358,328<!--/n--> bytes, healthy <!--n:image_healthy_s-->1.27<!--/n--> s after start |
| Search on Cloud Run | <!--n:cloud_hits-->122<!--/n--> of 182 questions found a right passage, <!--n:cloud_expected_hits-->121<!--/n--> on the laptop |

## Limits

- Costs are list prices plus estimated electricity. Nothing was paid. The CPU's power draw is an assumption, not a measurement.
- One laptop and one run per setting. With <!--n:m2_test_rows-->65<!--/n--> test rows, a loss of a few points in a format would go unseen.
- The router's inputs were measured on one day, and the hosted model's speed varied a lot between runs.
- The Cloud Run service is a trial that will be taken down. The API that this site uses came later and runs elsewhere ([architecture](../ARCHITECTURE.md)).

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup). The cloud steps use free plans only; how to remove each resource is in the [teardown table](../../README.md#resources-and-teardown-0).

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
