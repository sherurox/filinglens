# 0008: Route requests with a linear program

**Status:** accepted for the analyst crew, which uses its result. **Decided:** 26 November 2026.

## Context

Three backends can answer: the student on the GPU, the same student on the CPU, and a hosted model with a daily request limit. Three kinds of request need different quality, speed and context length. Sending each kind to the cheapest backend is simple, but the kinds compete for the same daily limit.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| Greedy: cheapest backend that is good enough, kind by kind | Easy to explain | Can't see that an earlier kind uses up what a later one needs | measured |
| **Linear program** | Meets all limits together, can split a kind between backends, and names the limit that makes a problem unsolvable | Needs measured inputs; harder to explain | measured |

## Decision

Minimize the daily cost at list prices, subject to accuracy floors, the hosted model's limits and each local backend's time. Keep the greedy rule as the baseline.

## Consequences

- **With the GPU on, both give the same routing.** The linear program saves nothing there.
- **With the GPU off, only the linear program serves everything,** for <!--n:router_gpu_off_usd_per_day-->$0.403769<!--/n--> a day at list prices. Greedy spends the hosted model's whole daily limit on the first kind and leaves the requests that only that model can answer.
- So the gain is finding a complete routing, not a lower price.
- The inputs were measured on one day. The hosted model's latency varied a lot between days, so the result should be recomputed before real use.
- The crew reads the result once, at the start. Nothing is rerouted while it runs.

**Evidence:** `bench/router_results.json`, `bench/m5_router_rule.json`, `notebooks/router.ipynb`, `src/filinglens/serve/router.py`, `src/filinglens/serve/greedy.py`.
