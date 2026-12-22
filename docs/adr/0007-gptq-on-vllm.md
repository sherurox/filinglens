# 0007: Serve the student as 4-bit GPTQ on vLLM

**Status:** accepted. **Decided:** 26 November 2026.

## Context

The same trained student can be served in several number formats. A smaller format leaves more GPU memory for parallel requests but may lose accuracy.

## Options

All measured on the same laptop, with 64 requests per setting:

| Build | Macro F1, development | p95 latency, 1 request at a time | Output tokens/s, 16 at a time |
|---|---|---|---|
| BF16, not quantized | 0.7414 | 0.9836 s | 291.75 |
| FP8 | 0.7168 | 0.6332 s | 412.96 |
| **GPTQ, 4 bits** | 0.7273 | <!--n:gptq_p95_c1-->0.5269<!--/n--> s | <!--n:gptq_tokens_per_s_c16-->358.17<!--/n--> |
| AWQ, 4 bits | 0.6256 | 0.5444 s | 358.93 |
| GGUF on the CPU | 0.6915 | 4.8413 s | 18.24 |

## Decision

Serve GPTQ. On development data its score was within the noise of the unquantized model, with about half the latency for single requests.

## Consequences

- The one test run detected no accuracy loss for any build. With 65 rows, a real loss of a few points could go unseen.
- FP8 is faster with 16 requests at a time, so it might have shortened the batch run, which used GPTQ as well.
- The CPU build is only a fallback for a machine without a GPU.

**Evidence:** `bench/serving.csv`, `bench/m5_serving_rule.json`, `src/filinglens/serve/vllm_server.py`.
