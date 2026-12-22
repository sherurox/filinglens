# 0011: Cap model calls in Postgres, and refuse when it can't count

**Status:** accepted. **Decided:** 18 December 2026.

## Context

Anyone can call the public `/answer` route, and each call uses the free quota of one API key. The first demo kept its counter in a file inside the container, which went back to zero whenever the instance restarted.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| A counter in memory or in a file | No database call | Every restart resets it, and a sleeping free service restarts often | measured on the first demo |
| Only a limit per visitor | Simple | Many addresses together still use up the quota | on paper |
| **One row per day in Postgres** | Survives restarts and holds for any number of instances | One more database call per answer | measured |

## Decision

One SQL statement adds 1 only while the count is below the cap, just before each model call. If the statement fails for any reason, the request is refused. A call that fails later isn't given back.

## Consequences

- Two requests at the same moment can't both take the last answer: the second waits for the row and then sees the new count. A test runs 20 threads against a cap of 7.
- When the database is down, live answers stop as well. That is intended: the search needs the same database anyway.
- One person can use up the day's 100 answers. The per-visitor limit slows this down and doesn't prevent it.

**Evidence:** `src/filinglens/api/quota.py`, `tests/test_api_quota.py`, `bench/ask_live_check_m10.json`.
