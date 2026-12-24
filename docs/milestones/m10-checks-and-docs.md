# M10: Checks, documentation and release

Make the project easy to check, read and run for someone who has never seen it.

## What

- Checks on every push: types, a floor under test coverage, known vulnerabilities, and secrets in the git history.
- A number checker: a marked number in the documents must equal the value in its measurement file.
- Architecture, design and security documents, and eleven decision records.
- These pages, built from the same files that are in the repository.
- A new README, a [tech report](../TECH_REPORT.md) that is also a PDF, and [release 1.0.0](../../CHANGELOG.md).
- A redesigned website in [release 1.1.0](../../CHANGELOG.md): every page in the menu has a moving picture, made from the measured data or showing how a part works.
- A correction in [release 1.1.1](../../CHANGELOG.md): growth and margins no longer mix restated and unrestated years ([what happened](m6-agents-and-mcp.md#a-wrong-figure-that-passed)).
- A [walkthrough video](../DEMO.md) of the whole project, 6:19 long.

## Why

Numbers in documentation go stale without anyone noticing. Here a wrong number stops the build. The pages come from the repository's own documents, so there is no second copy that can disagree.

## Results

| Check | What it found or enforces |
|---|---|
| Vulnerable packages | The first run failed on known vulnerabilities. Packages with a fix were updated. The rest are accepted, each with a reason and a review date |
| Secrets | No secret found in the whole git history. A self-test plants three fake ones and requires that they are found |
| Types | All of `src/` passes mypy in its default mode |
| Coverage | The tests must keep running at least 69% of lines and branches |
| Numbers | Every marked number is compared with its file on each push, and links to that file on this site |
| Links | Every link between this site's pages, and into the repository, must lead somewhere. Links to other sites aren't opened |
| Accessibility | axe checks every document page and one page of each other type, on a computer and a phone. It found tables that a keyboard couldn't scroll and a search button whose name didn't match its text; both are fixed |
| API rebuilt with one vulnerable package fixed | The live check passed again: ready after <!--n:ask_cold_ready_s-->22.078<!--/n--> s from sleep, answer <!--n:m10_cold_answer_s-->3.885<!--/n--> s later |
| Ask page after the redesign | The live check passed again before 1.1.0: all 13 points, on the published page (`bench/ask_live_check_t17.json`) |

## Limits

- The walkthrough video shows the site as it was in December 2026. It isn't made again when a page changes.
- None of these checks found the wrong ratios of version 1.1.0. A comparison with another system's answers did.
- Only marked numbers are checked. The check also can't tell whether the sentence around a number is right.
- axe finds only part of the possible accessibility problems. A pass is a minimum, not proof.
- Coverage counts code that ran, not results that were checked. Code that needs a GPU, a model server or a database is mostly outside it.
- mypy's default mode skips functions without annotations.
- Known security gaps are listed in the [security document](../../SECURITY.md).

## Reproduce

These run without a GPU or any account. pip-audit downloads its list of known vulnerabilities.

```bash
uv sync --all-groups
uv run ruff format --check . && uv run ruff check .
uv run --all-groups mypy
uv run --group agents --group api pytest --cov
uv run --no-project python scripts/audit_deps.py
PYTHONPATH=src python3 -m filinglens.bench.numbers check README.md SECURITY.md docs/*.md docs/*/*.md   # Python 3.11 or newer
bash scripts/gitleaks_selftest.sh "$(command -v gitleaks)" && gitleaks git --no-banner --redact .   # needs gitleaks 8.30.1
cd site && npm ci && npx playwright install --only-shell chromium && npm test && npm run build && npm run e2e   # Node 22.23.4 or newer
```
