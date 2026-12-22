# 0001: Do the heavy work in batch and publish files

**Status:** accepted. **Decided:** 4 December 2026.

## Context

The product needs risk labels for <!--n:tagged_paragraphs-->201,516<!--/n--> paragraphs, financial series and peers for <!--n:export_companies-->300<!--/n--> companies. The student model needs a GPU, and the only GPU is in a laptop. Hosting must cost nothing.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| Compute on request | Always current | Needs a GPU server around the clock; every visitor waits | on paper |
| **Compute once, publish files** | No server needed to read the explorer; every page is checked before it is published | Data is as old as the last export | measured |

## Decision

Label every paragraph in one batch run, export one JSON file per company, commit the files, and build static pages from them. Only the Ask page calls a server.

## Consequences

- The explorer keeps working when the API sleeps or fails.
- The batch run took <!--n:batch_wall_s-->18,906.3<!--/n--> seconds at <!--n:batch_rps-->10.553<!--/n--> requests a second. It can be stopped and resumed, because each result is stored under a hash of its paragraph.
- New filings appear only after another run and another commit.
- The exported data lives in git, which is fine at this size and would not be at a hundred times the size.

**Evidence:** `bench/batch_tag.json`, `bench/export.json`, `src/filinglens/app/batch_tag.py`, `src/filinglens/app/export.py`.
