# M9: The product

This website, and a public API behind its Ask page, for $0 and without a payment card.

## What

- The model from [M4](m4-fine-tuning.md) labeled every risk paragraph of the 300 companies.
- One data file per company, checked against a schema, and one page built from each.
- A public API with limits per address and per day.
- Recorded answers as a fallback, so the Ask page stays useful when the API is asleep or refuses.

## Why

Visitors should be able to try the result without installing anything. A static site can't break the way a server does, so everything that can be computed in advance is ([decision 0001](../adr/0001-batch-first.md)). Only a live question needs a server. The free hosts were tested against a committed rule before anything was deployed ([decision 0010](../adr/0010-free-hosting.md)).

## Results

| Part | Result |
|---|---|
| Labeling | <!--n:tagged_paragraphs-->201,516<!--/n--> paragraphs, <!--n:tagged_invalid-->198<!--/n--> with an invalid label, none lost; <!--n:batch_wall_s-->18,906.3<!--/n--> s for the main run at <!--n:batch_rps-->10.553<!--/n--> requests a second |
| Company data | <!--n:export_companies-->300<!--/n--> companies: <!--n:export_financials-->283<!--/n--> with financials, <!--n:export_risk-->294<!--/n--> with risk categories and peers. The others say why something is missing |
| Memory of the API under the free host's limits | <!--n:api_mem_peak_mib-->204.9<!--/n--> MiB; the rule allowed <!--n:gonogo_mem_limit-->460<!--/n--> of 512 |
| Search from outside | median <!--n:api_search_p50_s-->0.197<!--/n--> s, 95th percentile <!--n:api_search_p95_s-->0.316<!--/n--> s over 10 requests |
| Ask after the API had been asleep | ready after <!--n:m9_cold_ready_s-->27.058<!--/n--> s, answer <!--n:m9_cold_answer_s-->2.438<!--/n--> s later |

**The live check failed twice before it passed.** It opens the published page in a real browser, asks questions, and runs into both limits on purpose. In the first two runs, one answer never came. An experiment cleared the two most likely causes, and the true cause is unknown. The API now gives a stalled model call 8 seconds and tries once more. The third run passed every check, but nothing stalled in it, so the retry itself is proven by tests only.

**The daily limit fails safely.** If the API can't read its counter, it refuses the question instead of calling the model ([decision 0011](../adr/0011-daily-cap-fails-closed.md)).

## Limits

- The free host sleeps after 15 idle minutes, so a first question can wait about half a minute.
- The faithfulness of live answers hasn't been evaluated. Three were read by hand; one had a wrong source for a phrase.
- The five passages behind an answer are often the same paragraph from different years, so an answer can be right and still narrow.
- The model gave no valid "not a risk" label to any paragraph. Introductions are counted under a risk category.
- The limit per address depends on how the host forwards addresses, which it doesn't document.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup). The cloud steps use free plans only; how to remove each resource is in the [teardown table](../../README.md#resources-and-teardown-0).

vLLM and the FL-M4 student for the tagging; Neon, a Gemini free-tier key and Docker for the API; Node 22.23.4 or newer for the site. The go/no-go rule is committed before the measurement.

```bash
set -a; source .env; set +a
# batch tags (server in its own terminal), resumable; then the export
~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16
uv run python -m filinglens.app.batch_tag run --note "AC power, Best performance"
uv run python -m filinglens.app.export build
# API image: built and pushed by hand from the current commit
gh workflow run api-image.yml
# go/no-go on the image, then (after the Render deploy) the outside check
DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.gonogo run --note "AC power, Best performance"
uv run python -m filinglens.api.render_check --url https://filinglens-api-832c.onrender.com --image <image>
# site data: gallery (from the FL-M6 test run) and recorded answers (10 to 20 Gemini calls)
uv run python -m filinglens.app.gallery
uv run python -m filinglens.app.record_ask --url https://filinglens-api-832c.onrender.com --overwrite
# site: unit tests, build with its count check, browser tests, preview
cd site && npm ci && npx playwright install --with-deps --only-shell chromium
npm test && npm run build && npm run e2e
npm run preview; cd ..
# live check of the published Ask page (about 20 min, 2 Gemini calls; raises today's count for a few seconds)
DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.ask_live_check
```
