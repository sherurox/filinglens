# Security

FilingLens is a personal project with a public website and a small public API. It has no user accounts, takes no payments and doesn't ask visitors for personal data. This page says what could go wrong, what prevents it, and what is still open.

## Reporting a problem

Use GitHub's private form: **Security → Report a vulnerability** on [the repository](https://github.com/sherurox/filinglens/security/advisories/new). Please don't open a public issue for something that can be exploited. One person maintains this project in their spare time, so there is no guaranteed response time. Only the current `main` branch and the running site and API are supported.

## What is worth protecting

| Asset | Harm if it goes wrong |
|---|---|
| Gemini API key | Someone else uses up the free quota. No billing is linked, so no money can be lost |
| Database credentials (Neon) | The demo data or the daily counter could be changed or deleted. All of it can be rebuilt |
| The free quotas (Gemini, Render, Neon) | The live Ask page stops for the day or the month; the rest of the site keeps working |
| What visitors read | A wrong or manipulated answer that looks sourced |

## The public API

Code: `src/filinglens/api/`. "Address" means the client's IP address.

| Threat | Control | What remains |
|---|---|---|
| One visitor floods the API | 5 answers and 30 searches a minute per address (`src/filinglens/api/ratelimit.py`) | The windows are in memory and restart with the instance. Many addresses get around it. `/companies`, `/ready` and `/costs` query the database and have no limit, so they could use up Neon's monthly compute hours |
| Many visitors use up the model quota | At most 100 answers a day for everyone, counted in Postgres in one atomic statement before each call (`src/filinglens/api/quota.py`). If the counter can't be reached, the call is refused | Anyone willing to send 100 questions can switch live answers off for the day. The page then shows recorded answers |
| A forged client address | The address is read from the right end of `X-Forwarded-For`, by a fixed number of trusted proxies (`src/filinglens/api/hardening.py`) | The number, 3, was found by testing. If Render changes its proxies, the limit may group visitors or be avoidable. The daily cap doesn't depend on it |
| Oversized or malformed input | 4,096-byte body limit before parsing; length limits on every field | – |
| SQL injection | Every query passes values as parameters | – |
| Another website uses the API through a visitor's browser | CORS allows only the site's own origin | CORS is not access control: `curl` ignores it, by design |
| A stalled model call blocks the service | 8 seconds per attempt, one retry, 24 seconds in all | – |
| Errors reveal internals | `/ready` returns only the error's type; database errors give a plain 500 | A failed answer includes up to 200 characters of the model provider's error. The key is sent only in a header and never appears there |
| Misuse of the caller label | `X-User` is a free-text label for cost rows, cut to 64 characters. It is **not** authentication | Anyone can write any label |

FastAPI's generated documentation (`/docs`, `/openapi.json`) is public. It describes only the routes in this repository.

## Prompt injection

Text that a model reads can contain instructions. Here that is the visitor's question and the filings themselves.

**Public `/answer`.** The system prompt restricts the model to the numbered passages and asks for citations, but nothing filters the question or checks the answer's claims. A visitor can probably make it say something off-topic. The damage is limited by design:

- The model has no tools, no secrets in its prompt and no access to other visitors' questions.
- The visitor who writes the question is the only one who sees the answer. Nothing is stored and shown to others.
- The page shows the answer as plain text, never as HTML, and shows only links that start with `https://www.sec.gov/Archives/edgar/data/` (`site/src/lib/ask.ts`).
- The passages come from SEC filings in a fixed database. Visitors can't add documents.

**The analyst crew (local only).** It has four extra layers: instructions are removed from the question and from passages, the writer is told that both are data, and links and leaked prompt text in the answer are rejected (`src/filinglens/agents/guardrails.py`). In a red-team test it resisted <!--n:redteam_before_defended-->30<!--/n--> of <!--n:redteam_before_n-->38<!--/n--> attacks before these layers and <!--n:redteam_after_defended-->35<!--/n--> of <!--n:redteam_after_n-->35<!--/n--> after. The attacks and the filters have the same author and share phrasings, so this result holds for those templates, not for new attacks.

**The MCP server (local only).** It is read-only: its tools only select, and the database session refuses writes. It returns passages to the client **without** filtering, so the client's model must treat them as data.

## Secrets

- Local secrets are in `.env`, which git ignores. `.env.example` has the names only.
- Deployed secrets are in the host's own store (Render's environment, Google Secret Manager). None is in the image.
- gitleaks scans the whole git history on every push and every week, and a self-test plants fake secrets to prove the scan still works (`scripts/gitleaks_selftest.sh`). A pre-commit hook runs the same check before a commit.
- Two shapes of false positive are allowed, each only in named files (`.gitleaks.toml`).
- **If a secret leaks:** revoke it at the provider first, then replace it in the host. Removing it from git comes last, because a public commit must be treated as copied.

## Dependencies and builds

- `uv.lock` and `site/package-lock.json` pin every version. The API image installs from a list with hashes, on a base image pinned by digest, and runs as a user without privileges.
- The encoder files are checked against `api-model.sha256` before they go into an image.
- pip-audit checks every locked Python package on each push and each week. An accepted vulnerability needs a reason and a review date in `audit-exceptions.toml`; the check fails when the date passes. None of the accepted ones is in the API image.
- Workflows get read access to the repository only. Two get more: the image build may push packages, and the site's deploy job may publish the site.

## Privacy

- **Questions** go to Google's Gemini API on its free tier, where Google may use them to improve its products. The Ask page says so and asks visitors not to include anything personal.
- **FilingLens doesn't store questions.** Request logs hold the method, path, status, duration and a salted hash of the address. Cost rows hold the caller label, token counts, times and any error, not the question or the answer.
- GitHub, Render and Neon keep their own logs, under their own policies.

## Known gaps

1. **The old Cloud Run demo** (FL-M5) runs an earlier image without the per-address limit or the shared daily cap, and uses the same free model quota. It is limited to one instance and ends when its trial project is deleted (README, Resources and teardown).
2. **The API's database role can write.** It creates its own counter and cost tables. A separate role with only the rights it needs would limit the harm of a leaked credential.
3. **GitHub Actions are pinned by version tag, not by commit.** A moved tag would run different code.
4. **The site's build tools** have `npm audit` findings without a compatible fix, some rated high ([list for later](docs/LATER.md)). They run only at build time, on this repository's own files.
5. **Three read-only routes have no rate limit** (see the first table).
6. **The faithfulness of live answers hasn't been evaluated.** A citation shows which passage was cited, not that the passage supports the sentence.
