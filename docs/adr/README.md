# Decision records

One page per major choice: the situation, the options, what was chosen, and what it costs. They were written on 22 December 2026 from the rules, measurements and notes made at the time, and "Decided" gives the original date. In the options tables, **measured** means that this project ran it; **on paper** means that it was compared by its documentation or terms only.

| # | Decision | Decided |
|---|---|---|
| [0001](0001-batch-first.md) | Do the heavy work in batch and publish files | 4 Dec 2026 |
| [0002](0002-spark-iceberg-dbt.md) | Spark into Iceberg, then dbt tables that rebuild from scratch | 16–17 Nov 2026 |
| [0003](0003-silver-labels.md) | Label with open models, and call the labels silver | 19 Nov 2026 |
| [0004](0004-company-filter-exact-search.md) | Search within one company, exactly, without a vector index | 24 Nov 2026 |
| [0005](0005-rules-before-test.md) | Commit the decision rule before each test run | 24 Nov 2026 |
| [0006](0006-distilled-student.md) | Distill a small student, and ship the one trained on fewer rows | 24 Nov 2026 |
| [0007](0007-gptq-on-vllm.md) | Serve the student as 4-bit GPTQ on vLLM | 26 Nov 2026 |
| [0008](0008-router-as-linear-program.md) | Route requests with a linear program | 26 Nov 2026 |
| [0009](0009-crew-with-a-code-checker.md) | Build the crew as an explicit workflow with a checker in code | 28 Nov 2026 |
| [0010](0010-free-hosting.md) | Host on GitHub Pages, Render and Neon, without a payment card | 4–22 Dec 2026 |
| [0011](0011-daily-cap-fails-closed.md) | Cap model calls in Postgres, and refuse when it can't count | 18 Dec 2026 |
