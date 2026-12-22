# 0010: Host on GitHub Pages, Render and Neon, without a payment card

**Status:** accepted. **Decided:** 4 December 2026; confirmed by measurement on 22 December.

## Context

The first public demo ran on Cloud Run under a Google Cloud trial that ends in February 2027. The project's rule is that hosting costs nothing and no payment card is stored anywhere, so that a mistake or an attack can't create a bill.

## Options

Terms as read on 4 December 2026; they may have changed.

| Part | Chosen | Not chosen, and why | Basis |
|---|---|---|---|
| Website | **GitHub Pages** | Netlify: each deploy uses up a monthly credit | on paper |
| Site generator | **Astro Starlight** | Material for MkDocs: at the end of its life | on paper |
| API | **Render, free web service** | Fly.io and Koyeb ask for a card; Hugging Face charges for servers that run code | on paper |
| Database | **Neon** | Render's free Postgres expires after 30 days | on paper |

The API's fit was then **measured**: the image had to run with 512 MB of memory and a tenth of a CPU, under limits committed beforehand.

## Decision

Use these four, with the API image on GitHub's registry. If the measurement had failed, the site would have shown recorded answers only.

## Consequences

- The image used at most <!--n:api_mem_peak_mib-->204.9<!--/n--> MiB and was ready in <!--n:api_cold_start_s-->11.75<!--/n--> seconds in that test.
- On Render itself, a sleeping service took <!--n:ask_cold_ready_s-->22.078<!--/n--> seconds to answer in the latest check. The page says that it is waking up.
- The encoder had to run without PyTorch, as an 8-bit ONNX model. It finds slightly fewer passages than the original.
- The API is one small instance without a promise of availability. The site is built so that this shows as recorded answers, not as errors.

**Evidence:** `bench/render_gonogo.json`, `bench/m9_render_rule.json`, `bench/ask_live_check_m10.json`, `Dockerfile`.
