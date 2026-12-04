# Cloud Run demo video (FL-M5 API, recorded in FL-M8)

A screen recording of the FL-M5 search-and-answer API running on Cloud Run, made while the Google Cloud trial is live (spec M8.1, closing M5.7). It shows the five public routes in order: `/health`, `/companies`, `/search`, `/answer`, `/costs`.

**Video:** [`fl-m5-cloudrun-demo.mp4`](https://github.com/sherurox/filinglens/releases/download/fl-m5-cloudrun-demo/fl-m5-cloudrun-demo.mp4), release [`fl-m5-cloudrun-demo`](https://github.com/sherurox/filinglens/releases/tag/fl-m5-cloudrun-demo).

| | |
|---|---|
| Recorded | 4 Dec 2026, 23:12 UTC, Windows Snipping Tool (screen recording of the WSL terminal) |
| File | 6,093,533 B, 21.6 s, H.264 1918×1080 at 30 fps, silent audio track; sha256 `668619c5b4dd55cb6455fc56eaf67d1fb2c63fada0ef7c46fd9988d1fc17da78` |
| Service | `filinglens-api`, revision `filinglens-api-00001-8dq`, `us-east1`; image by digest `sha256:8734b2775366a14e13795190208224822ab35770081da91e8ffce7aee68155b3`, built from `dd18d48` in FL-M5 (the image FL-M5 measured; not rebuilt) |
| Script | `scripts/fl_m8_demo.sh` (curl + jq). It saved every response body; they are committed in `bench/m8_cloudrun_demo/` |
| Gemini | 1 `/answer` call (free tier; the FL-M8 cap was 3) |

The video is short: each screen is on for about 3 seconds. The numbers below are the ones it shows, read from the saved responses rather than from the video.

## What it shows

Client times are wall time from the laptop to `us-east1`, network included (`bench/m8_cloudrun_demo/calls.txt`).

| Step | Request | Result | Client time | File |
|---|---|---|---|---|
| Warm-up (before the recording starts) | `GET /health` | 200, database reachable; the first request after 32 minutes idle (last request 22:39:51 UTC), consistent with FL-M5's measured 9.4 s cold start (startup log not checked) | 9.342 s | `warmup.json` |
| 1 | `GET /health` | `{"status": "ok", "database": true, "spend_usd": 0}` | 0.154 s | `health.json` |
| 2 | `GET /companies` | 77 companies in six sectors | 0.146 s | `companies.json` |
| 3 | `POST /search` AEP, "What affects the ability to build generation capacity?", k 3 | 3 hits from AEP's 10-Ks: scores 0.664161 (FY2025), 0.655708 (FY2023), 0.65292 (FY2019), each with its SEC filing link | 0.443 s | `search.json` |
| 4 | `POST /answer`, same question | `gemini-3.1-flash-lite` answers from the top 5 excerpts and cites [1] (FY2025) and [2] (FY2023); Gemini latency 1.222 s, 1,132 prompt / 136 output tokens; list price $0.000487, actual spend $0 | 1.567 s | `answer.json` |
| 5 | `GET /costs` | The cost meter's last 30 days on Neon: route `answer`, backend `gemini`: 24 requests, 26,446 prompt / 2,668 output tokens, p95 latency 24.57 s, 2 errors, list-price total $0.0106135; actual spend $0 | 0.133 s | `costs.json` |

The rehearsal at 22:29 UTC showed 23 requests and the same 2 errors (`bench/m8_cloudrun_demo/rehearsal_costs.json`, 0 Gemini calls), so the recording added exactly its one call. The list-price total is what the same tokens would cost on the paid tier; nothing was billed.

## $0 check before recording

`bench/m8_cloudrun_freecheck.txt` (`scripts/fl_m8_freecheck.sh`, read-only; every line PASS):

- the project's billing is the trial account, and that account is open;
- read by hand in the console: 83 trial days and $300.00 of credit left, and $0.00 cost after credits this month;
- Cloud Run at most 1 instance, at least 0 (scales to zero);
- budget alert "filinglens-run 5 USD" with thresholds 50 / 90 / 100%;
- Artifact Registry 181.361 MB (free: 0.5 GB); 2 active secret versions (free: 6).

The script printed the teardown before anything was recorded (below).

## Finding: a stale database connection after Neon suspends

The first recording attempt, ten minutes after a rehearsal, got HTTP 500 from `/health`. The service's logs show the cause:

- 22:39:17 UTC: `psycopg.errors.AdminShutdown: terminating connection due to administrator command`
- 22:39:51 UTC: `psycopg.OperationalError: the connection is closed`

The API opens one Postgres connection when the instance starts and keeps it for the instance's life, with no reconnect. Neon suspends its compute after 5 minutes without activity and closes that connection. Cloud Run keeps an idle instance for up to about 15 minutes. So an instance that outlives Neon's idle window answers every database route with 500 until Cloud Run replaces it. The rehearsal had created exactly such an instance.

The deployed image wasn't changed: the video shows the image FL-M5 measured. Instead, the recording was made after 32 minutes without requests: the warm-up got a 200 (a working connection), and everything from the warm-up (23:12:09 UTC) to `/costs` (23:13:10 UTC) took 61 s, well inside Neon's 5-minute window. The fix (reconnect on `OperationalError`, or a pool that checks a connection before use) is recorded in `docs/LATER.md` for FL-M9, whose public API runs on Render and Neon and has the same shape. FL-M5's checks likely didn't meet this because their requests came after long idle periods, each starting with a cold start (not verified).

## Limits

- One recorded run: one question, one company, one `/answer` call. A demonstration, not a measurement; FL-M5's checks (`bench/cloud_run_check.json`) are the measurements.
- Client times include the network from one laptop and are single samples.
- The service fails in the window described above; anyone calling the URL between about 5 and 15 minutes after the last request can get a 500.
- The answer is not evaluated for faithfulness here (FL-M7 evaluated the FL-M6 crew, not this route).

## Reproduce

```bash
cd ~/code/filinglens && set -a && source .env && set +a
TRIAL_CREDIT_LEFT=<USD> TRIAL_DAYS_LEFT=<n> NET_COST=<USD> bash scripts/fl_m8_freecheck.sh   # console values by hand
# leave the service idle for at least 15 minutes, then:
bash scripts/fl_m8_demo.sh --no-answer   # 0 Gemini calls
bash scripts/fl_m8_demo.sh               # 1 Gemini call; refuses after 3 in total
```

## Teardown

| Resource | Teardown |
|---|---|
| Release `fl-m5-cloudrun-demo` (the video) | `gh release delete fl-m5-cloudrun-demo --cleanup-tag --yes` |
| Google Cloud project `filinglens-run-261127` (service, registry, secrets, service account) | `gcloud projects delete filinglens-run-261127` |
| Budget alert on the trial billing account | `gcloud billing budgets list --billing-account="$GCP_BILLING"`, then `gcloud billing budgets delete <budget-id> --billing-account="$GCP_BILLING"` |

The full list is in the README's "Resources and teardown ($0)".
