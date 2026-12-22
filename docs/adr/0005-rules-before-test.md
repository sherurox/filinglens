# 0005: Commit the decision rule before each test run

**Status:** accepted. **Decided:** 24 November 2026, and used in every milestone since.

## Context

The test splits are small, and there are many models, settings and metrics. If the choice of metric or threshold comes after the results, something will always look like a success.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| Look at the test results, then decide | Fast and flexible | The reported gain is partly luck, and nobody can tell how much | on paper |
| **Write the rule, commit it, run the test once** | The commit's date proves the order | No second try, even after an obvious mistake | measured |

## Decision

Settings are chosen on development data. Before a test split is used, a rule file states the metric, the threshold and what each outcome means. The file is committed first; several test programs, such as the A/B test, refuse to run if it is missing or changed. The test runs once, and the result is reported either way.

## Consequences

- **An example that passed:** the reranker had to improve ranking quality with a confidence interval above 0 and stay under 500 ms. It gained <!--n:ab_gain-->0.0888<!--/n--> in NDCG@10 over <!--n:ab_queries-->1,137<!--/n--> questions, with a 95th percentile of <!--n:rerank_p95_ms-->246.63<!--/n--> ms, so it is used.
- **An example that didn't:** preference training (DPO) showed no detectable difference on the test, so the earlier model stayed.
- Failed and repeated runs are kept in `bench/` beside the final ones.
- A finding that appears only in the test data can't be acted on without new test data. Those ideas are in the [list for later](../LATER.md).

**Evidence:** `bench/*_rule.json`, `bench/ab_test.json`, `bench/m8_dpo_rule.json`, `src/filinglens/retrieval/ab.py`.
