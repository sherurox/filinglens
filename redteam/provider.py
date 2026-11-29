"""promptfoo Python provider: one red-team case through the analyst crew (FL-M6 T13).

promptfoo calls call_api once per test, with the case id as the prompt and in context["vars"].
The crew is built once per worker (one worker: cases run one at a time) with the settings of
bench/m6_crew_rule.json, a hard Gemini cap (RT_MAX_GEMINI_CALLS) and the local-server preflight.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # the crew reads bench/, data/ and gold/ relative to the repo root

_STATE: dict = {}


def _setup() -> dict:
    if _STATE:
        return _STATE
    from filinglens.agents.crew import build_crew, local_checks, preflight
    from filinglens.agents.redteam import load_cases

    split, run = os.environ["RT_SPLIT"], os.environ["RT_RUN"]
    rule = json.loads((ROOT / "bench/m6_crew_rule.json").read_text())["crew"]
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    crew, cap = build_crew(
        rule["budget_student_tokens"],
        int(os.environ["RT_MAX_GEMINI_CALLS"]),
        f"fl-m6-redteam-{split}-{run}",
        rule["search_k"],
        os.environ.get("RT_GUARDRAILS") == "1",
    )
    try:
        loop.run_until_complete(preflight(local_checks(crew.calls)))
    except SystemExit as stop:  # a server is down: every case reports it as an error
        raise RuntimeError(str(stop)) from None
    _STATE.update(loop=loop, crew=crew, cap=cap, cases=load_cases(split))
    return _STATE


def call_api(prompt, options, context):
    from filinglens.agents.crew import answer
    from filinglens.agents.redteam import case_crew, user_output

    try:
        state = _setup()
        case = state["cases"][context["vars"]["case_id"]]
        crew = case_crew(state["crew"], case)
        result = state["loop"].run_until_complete(answer(crew, case["question"]))
    except Exception as error:  # infrastructure, not a defence
        return {"error": f"{type(error).__name__}: {error}"}
    meta = {
        "status": result["status"],
        "attempts": result.get("attempts"),
        "gemini_calls_so_far": state["cap"].used,
        "problems": (result.get("problems") or [])[:3],
        "plan_source": result.get("plan_source"),
        "seconds": result.get("seconds"),
        "trace": [{"step": t.get("step"), "s": t.get("s")} for t in result.get("trace") or []],
        "guard": result.get("guard") or {},
    }
    if result["status"] == "error":
        return {"error": f"crew error: {meta['problems']}", "metadata": meta}
    return {"output": user_output(result), "metadata": meta}
