# Costs

FilingLens is built and hosted for $0. This page says why each service is free, what happens at its limit, and how to remove everything.

"$0" means money paid to a provider. The laptop, its electricity and the author's time are not counted.

## What runs in public

| Service | Does | Free limit that matters | At the limit |
|---|---|---|---|
| GitHub Pages | This website | Free for public repositories | – |
| GitHub Container Registry and Actions | The API image, tests, deploys | Free for public repositories | – |
| Render, free web service | The API behind Ask | 512 MB of memory, 0.1 CPU, 750 hours a month; sleeps after 15 idle minutes | The service stops until the next month |
| Neon, Free plan | Passages, vectors, counters | 1 GB per project; sleeps after 5 idle minutes | Requests fail, and Ask shows recorded answers |
| Gemini API, free tier | Writes the answers | 500 requests a day for the model used | The API stops earlier, at its own limit of 100 answers a day |

No payment card is stored with any of these hosts, so a mistake or an attack can stop a service but can't create a bill ([decision 0010](adr/0010-free-hosting.md)). The limits are the ones that applied when each part was set up, between November and December 2026.

## What was used on the way

| Service | Used for | Why it was free |
|---|---|---|
| BigQuery sandbox | A cloud copy of the tables ([M1](milestones/m1-data-foundation.md)) | No billing account |
| Databricks Free Edition | One rerun of the Spark job | No card; daily quota |
| Kaggle | GPUs for the 8B teacher model ([M4](milestones/m4-fine-tuning.md)) | About 30 GPU hours a week |
| Google Cloud trial | The first public API ([M5](milestones/m5-serving.md)) | $300 of trial credit, never upgraded. A check on 4 December 2026 showed $0.00 after credits ([record](../bench/m8_cloudrun_freecheck.txt)) |

## What the traffic would cost

Every model call is metered at its public list price, although nothing is charged. In a replay of <!--n:meter_rows-->251<!--/n--> requests over three model backends, the total was <!--n:meter_total_usd-->$0.0061<!--/n-->. The share of each backend and the assumptions about electricity are in the [experiments log](EXPERIMENTS.md#cost-meter).

## Every resource, and how to remove it

A row is added here before a resource is created. The table is in the [README](../README.md#resources-and-teardown-0).

<!--section:README.md|Resources and teardown ($0)-->
