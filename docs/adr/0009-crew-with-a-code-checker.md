# 0009: Build the crew as an explicit workflow with a checker in code

**Status:** accepted. **Decided:** 28 November 2026.

## Context

An analyst question needs a plan, searches, reported figures and a written answer. A language model writes fluent wrong numbers, so a wrong figure must stop the answer. The hosted model allows 500 requests a day.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| CrewAI: one model-driven agent per role | Less code for the roles | Each agent loops over model calls, which uses up the daily limit; the cost meter needs a wrapper; telemetry is on by default | on paper |
| **LlamaIndex Workflows: typed steps** | The checker is an ordinary step, and "withhold the answer" is a visible branch | The design of the roles is our own code | measured |

## Decision

Two steps call a model (planner and writer) and two are code (retriever and checker). The checker compares every figure in the draft with the filings' financial data and requires a citation for every sentence. A failed draft goes back once with its problems listed. If it fails again, the answer is withheld.

## Consequences

- On 30 test questions, <!--n:crew_success-->21<!--/n--> met all five points of the written rubric, and 2 answers were withheld. The run used <!--n:crew_gemini_calls-->34<!--/n--> hosted calls.
- The checker catches wrong figures. It doesn't catch a sentence that misreads its source, which was the most common failure.
- The checker is only as good as its table. One figure passed because the table was wrong in the same way (Merck 2019, [fixed in 1.1.1](../milestones/m6-agents-and-mcp.md#a-wrong-figure-that-passed)).
- Neither withheld answer had a wrong figure. The checker had split a sentence at an abbreviation ("J.", "L.P."), a known fault kept as measured.
- The crew needs the laptop's models, so the public API uses a simpler path: one search and one model call.

**Evidence:** `bench/agent_run_test_test.json`, `bench/agent_score_test_test.json`, `docs/AGENT_RUBRIC.md`, `src/filinglens/agents/crew.py`, `src/filinglens/agents/numbers.py`.
