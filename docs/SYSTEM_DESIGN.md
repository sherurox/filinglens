# System design: failure and growth

> **This page is design, not measurement.** It says how the system is expected to behave under failure and growth. Where a statement was tested, the evidence is named. Numbers marked as estimates are arithmetic on measured values, and nobody has run the larger system.

How the parts fit together is in the [architecture](ARCHITECTURE.md); why they were chosen is in the [decision records](adr/README.md).

## What the system promises

| Part | Promise |
|---|---|
| Explorer pages | Work whenever GitHub Pages works. They need no server of this project |
| Ask | Shows either a live answer with links, or a recorded one with a plain reason |
| Cost | $0. No payment card is stored with any host, so overuse stops a service instead of creating a bill |

There is no promised uptime for the API. It is one free instance that sleeps.

## What happens when something fails

| Failure | Behavior | Tested? |
|---|---|---|
| The API is asleep | The page polls `/health` until it wakes, then sends the question once | Yes, live: awake after <!--n:ask_cold_ready_s-->22.078<!--/n--> s (`bench/ask_live_check_m10.json`) |
| The API is down | Recorded answer | Yes, browser tests with the API blocked |
| The database suspends and closes its connections | The pool checks each connection before use and replaces dead ones | Yes, live, after 420 idle seconds (`bench/render_check.json`) |
| The database is down | Search and answers fail; the cap refuses model calls | Partly: unit tests for the cap |
| The model stalls | 8 s limit, one retry on a new connection, 24 s in all | Tests only; no live run has needed the retry |
| The model refuses or is overloaded | One retry for an overload, then an error that includes the passages found | Unit tests |
| Today's answers are used up | 503 with the seconds until the reset; recorded answer | Yes, live |
| A bad image is deployed | Set the image tag back by hand. The live check is run by hand after each deploy | The check, yes; a rollback under pressure, no |
| The laptop is lost | The site and the API keep running. Labels, results and code are in git; the data can be downloaded and rebuilt; the model adapter would have to be retrained | No |

**The two weakest points today:** deploys and live checks are manual, so a broken deploy lasts until somebody looks; and the trained adapter exists only on the laptop.

## Where it would break first

With growing traffic, the limits are reached in this order:

1. **The daily cap: 100 answers for all visitors.** This is a chosen limit, below the hosted model's free quota.
2. **The hosted model's free quota,** shared with the project's own runs.
3. **The API instance:** a tenth of a CPU, and the encoder uses one thread. Searches are the heavy local work.
4. **The database's free compute hours** each month. Traffic spread over the whole day is worse than a burst, because the database can then never suspend.

The website isn't on the list. Its pages are static files served by GitHub.

With growing data, **storage comes first.** The live database holds <!--n:demo_chunks-->59,263<!--/n--> of the project's <!--n:all_chunks-->203,200<!--/n--> passages, in <!--n:demo_chunks_bytes-->316,145,664<!--/n--> bytes. *Estimate:* all passages would need about 1.08 GB at the same size per passage, which is about the free plan's limit of 1 GB. That is why Ask covers fewer companies than the explorer.

Search time does **not** grow with the number of companies, because each search reads one company's passages only.

## How it would grow

### Step 1: about ten times the visitors

Still one instance; mostly money and settings.

- Move to a paid model quota with a budget limit at the provider, and raise the cap to match. The cap stays, because it is the only limit that covers everyone.
- Use an instance that doesn't sleep.
- **Cache answers** by company, normalized question and data version. The passages change only when a company files its next annual report. This is the cheapest improvement, and the only one that also lowers the load on the model.
- Put a limit on the three read-only routes that have none (see [security](../SECURITY.md)).

### Step 2: several instances

- The per-visitor windows are in memory, so each instance would count separately. They move to a shared store, such as Redis or Postgres. The daily cap already works with any number of instances.
- Database connections are limited by a small pool per instance. With many instances, a pooler goes in between.
- Deploys need a health gate and an automatic rollback, using the checks that are run by hand today.

### Step 3: every US filer, updated daily

This changes the batch half, not the public half.

- **Find new filings** from the SEC's daily index, instead of downloading a fixed list of companies. The limit of 10 requests a second stays; whether it is enough for a busy day would have to be checked first.
- **Label only what is new.** Batch tagging already skips paragraphs it has done, by a hash of the text. *Estimate:* at the measured <!--n:batch_rps-->10.553<!--/n--> requests a second, one laptop GPU labels about 38,000 paragraphs an hour.
- **Load incrementally.** The Spark job and the dbt models rebuild everything today. They would need merges by filing, and a warehouse that allows them.
- **Take the exported data out of git,** into object storage with a version in the path, so that a page always reads one consistent export.
- **Partition the passage table by company** when it no longer fits in memory. An approximate index is still not needed while questions name a company.

### If questions could span all companies

This is the one feature that breaks the current design. Searching everything found a relevant passage in the top 10 for only <!--n:recall_all-->0.2967<!--/n--> of development questions, because companies copy each other's wording. It would need a first step that picks the companies, the reranker in production, and an approximate index with a measured loss. The reranker needs a GPU to be fast enough, so the public half would no longer be free.

## What to watch

Proposed signals and limits. Today only the logs, the cost table and the checks run by hand exist.

| Signal | Proposed limit | Why |
|---|---|---|
| Share of questions that get a live answer | Below 80% in a day | The best single measure of what visitors experience |
| Time to an answer when awake, 95th percentile | Above 10 s | The model's latency varies most |
| Answers used today | Above 80 of 100 | Warns before the cap closes Ask |
| Share of model calls that needed a retry | Above 10% | A retry isn't logged today; the counter has to come first |
| Share of answers without a citation | Any increase after a change | Cheap to compute, and an early sign of a worse prompt or model |

## Choices to revisit

| Choice | Fine because | Revisit when |
|---|---|---|
| One database for passages, counters and costs | Small, and one thing to run | Passages need more memory, or a leaked credential must do less harm |
| Files in git as the hand-over between the two halves | Reviewed, versioned, free | The export outgrows a few tens of megabytes |
| A model that labels introductions as risks | The page says so | The mixes are used for more than a rough comparison |
| No evaluation of live answers | The page says that answers can be wrong and links each source | Before anyone relies on it |
