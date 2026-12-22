"""Hallucination check: the share of figures in answers that fail the FL-M6 numbers checker,
before (the FL-M5 /answer path) and after (the FL-M6 crew) (FL-M7 T1).

One yardstick for both systems: numbers.check_answer against the get_financials values for the
question's companies and fiscal years (numbers.allowed_values), so a difference between the two
comes from the system, not from different allowed lists. Each figure gets one class:
- matched: it equals a reference value (figures.figure_matches, as the crew's checker);
- in_excerpts: no reference value matches, but the same number, in the same unit family, appears
  in the text the model was given (an excerpt or, for the crew, a figure line). Grounded, but not a
  checked financial figure: "a 10% rise in fuel prices" quoted from Item 1A;
- unsupported: it appears nowhere in the model's inputs. The hallucination proper.

"The same number" reuses figure_matches: a source figure counts if its value lies within the
answer figure's rounding ("10%" in the answer, "10.4%" in an excerpt). Unit families: money; share
(percent and percentage points); a bare number pairs with any family only at its own scale.

Limit: both sides are read by numbers.find_figures, so a number written in words ("ten percent")
is not a figure in the inputs, and an answer that turns it into "10%" counts as unsupported.

The two systems (T1 piece 2):
- before: the FL-M5 /answer path, rebuilt locally because Neon holds only the 77 ret-dev
  companies: the API's int8 query encoder, per-company exact inner-product search over the agents
  schema (all years, no reranker), the top ANSWER_CONTEXT_CHUNKS excerpts, api.logic's prompt,
  Gemini with the API's client settings. A two-company question gets one call per company, as two
  /answer requests would; the texts are joined, each prefixed by its ticker.
- after: the FL-M6 crew's records on disk (data/interim/agents/answers_<split>_<tag>.jsonl); no new
  calls. Scored twice: the delivered text (status answered) and the last draft (blocked included).

An answer with no figures has nothing to fail (dev: the FL-M5 path stated none), so each answer is
also checked with the FL-M6 rubric's R1 (agents.score.r1, the rule D1 used): does it state every
figure the question asks for, correctly? Figure shares say how often a stated number is wrong; R1
says whether the asked numbers are there at all.

    uv run --group api --group agents python -m filinglens.eval.hallucination before \
        --split dev --tag dev --max-gemini-calls 12
    uv run --group api --group agents python -m filinglens.eval.hallucination report \
        --split dev --before-tag dev --after-tag dev3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.agents.figures import figure_matches
from filinglens.agents.numbers import Allowed, Figure, allowed_values, check_answer, find_figures
from filinglens.agents.questions import load_questions
from filinglens.agents.score import r1, wilson
from filinglens.agents.tools import ToolError, check_years
from filinglens.api.logic import ANSWER_CONTEXT_CHUNKS, ANSWER_MAX_TOKENS, Hit, answer_messages

CLASSES = ("matched", "in_excerpts", "unsupported")
FAMILY = {"money": "money", "percent": "share", "points": "share", "bare": "bare"}


def yardstick(financials: Iterable[dict]) -> list[Allowed]:
    """The reference values for one question: get_financials results for each of its companies
    over the question's fiscal years. Peers' figures are not included (see the rule file)."""
    return allowed_values(financials=financials)


def same_number(fig: Figure, source: Figure) -> bool:
    """True if `source` (from the model's inputs) is the number `fig` (from the answer) states,
    up to the answer's rounding. Signs are ignored: "a decline of 5%" quotes "-5%"."""
    a, b = FAMILY[fig.kind], FAMILY[source.kind]
    if a != b and "bare" not in (a, b):
        return False
    actual = abs(source.stated) * source.scale
    return figure_matches(abs(fig.stated), fig.decimals, fig.scale, actual)


def classify(answer: str, allowed: Iterable[Allowed], inputs: str) -> dict:
    """Every figure in `answer`, classed matched / in_excerpts / unsupported, with counts.

    `inputs` is all the text the model was given (prompt excerpts, figure lines). The verdict per
    figure is check_answer's; find_figures gives the same figures in the same order, so the two
    lists are zipped (strict: a length mismatch is a bug and raises).
    """
    check = check_answer(answer, allowed)
    sources = find_figures(inputs)
    items = []
    for fig, row in zip(find_figures(answer), check.figures, strict=True):
        if row["matched"] is not None:
            cls = "matched"
        elif any(same_number(fig, s) for s in sources):
            cls = "in_excerpts"
        else:
            cls = "unsupported"
        items.append({**row, "class": cls})
    counts = Counter(i["class"] for i in items)
    return {
        "figures": len(items),
        "failing": counts["in_excerpts"] + counts["unsupported"],
        **{c: counts[c] for c in CLASSES},
        "items": items,
    }


# ---------------------------------------------------------------- the two systems (piece 2)

AGENT_ANSWERS = Path("data/interim/agents")
OUT_DIR = Path("data/interim/eval")
SYSTEMS = ("before", "after_delivered", "after_last_draft")


def valid_years(years: Iterable[int]) -> list[int]:
    """The question's years that get_financials accepts (a missing_data question may name one it
    rejects; the crew got an "unavailable" line for it, so it adds no reference value)."""
    out = []
    for y in sorted(set(years)):
        try:
            check_years([y], required=True)
        except ToolError:
            continue
        out.append(y)
    return out


def financials(tools: Any, q: dict) -> list[dict]:
    """get_financials for each of the question's companies over its fiscal years."""
    years = valid_years(q["fiscal_years"])
    return [tools.get_financials(c["ticker"], years) for c in q["companies"]] if years else []


async def before_one(tools: Any, llm: Any, q: dict) -> dict:
    """One question through the FL-M5 /answer path (one Gemini call per company)."""
    vector = tools.embedder.embed_queries([q["question"]])[0]
    multi = len(q["companies"]) > 1
    parts, inputs, chunk_ids, errors, calls = [], [], [], [], 0
    for ref in q["companies"]:
        company = tools.company(ref["ticker"])
        rows = tools.db.search(company.cik, vector, None, ANSWER_CONTEXT_CHUNKS)
        hits = [
            Hit(r["chunk_id"], company.ticker, int(r["period_year"]), r["accession"],
                r["heading"], r["text"], float(r["dense_score"]))
            for r in rows
        ]  # fmt: skip
        if not hits:
            errors.append(f"{company.ticker}: no excerpts")
            continue
        conv = answer_messages(company.ticker, q["question"], hits)
        inputs.append(conv[1]["content"])
        chunk_ids += [h.chunk_id for h in hits[:ANSWER_CONTEXT_CHUNKS]]
        reply = await llm.chat(conv, None, ANSWER_MAX_TOKENS)
        calls += 1
        if reply.error:
            errors.append(f"{company.ticker}: {reply.error}")
            continue
        text = reply.text.strip()
        parts.append(f"{company.ticker}: {text}" if multi else text)
    return {
        "qid": q["qid"],
        "template": q["template"],
        "status": "error" if errors else "answered",
        "answer": "\n\n".join(parts),
        "inputs": "\n\n".join(inputs),
        "chunk_ids": chunk_ids,
        "errors": errors,
        "gemini_calls": calls,
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def run_before(
    questions: list[dict], tools: Any, llm: Any, out: Path, max_calls: int
) -> dict:
    """Every question not yet in `out`, appended one line at a time (a crash never loses an answer
    already paid for; a rerun resumes and never asks a done question again). Stops before a
    question whose calls would pass `max_calls`. A question that hits the daily quota is not
    written (so a rerun after the reset asks it) and stops the run; any other error is written
    and counts as not scored."""
    done = {r["qid"] for r in read_jsonl(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    calls, stopped, new = 0, None, 0
    for q in questions:
        if q["qid"] in done:
            continue
        if calls + len(q["companies"]) > max_calls:
            stopped = f"call cap {max_calls} reached before {q['qid']}"
            break
        rec = await before_one(tools, llm, q)
        calls += rec["gemini_calls"]
        if any(e.split(": ", 1)[-1].startswith("quota:") for e in rec["errors"]):
            stopped = f"daily quota reached at {q['qid']} (not written)"
            break
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        new += 1
        print(f"{q['qid']} {rec['status']} calls={calls}", flush=True)
    return {
        "already_done": len(done),
        "answered_now": new,
        "gemini_calls": calls,
        "stopped": stopped,
    }


def crew_texts(rec: dict) -> dict:
    """What the crew's writer was given and what it wrote."""
    inputs = (rec.get("excerpts") or "") + "\n\n" + "\n".join(rec.get("figure_lines") or [])
    delivered = rec.get("answer") if rec.get("status") == "answered" else None
    return {"inputs": inputs, "delivered": delivered, "last_draft": rec.get("last_draft") or ""}


def score_question(q: dict, allowed: list[Allowed], before: dict | None, crew: dict | None) -> dict:
    """The three classifications of one question; None where that system has no text."""
    row: dict = {"qid": q["qid"], "template": q["template"], "answerable": q["answerable"]}
    row["before_status"] = before["status"] if before else "missing"
    row["before"] = None
    if before is not None and before["status"] == "answered":
        row["before"] = classify(before["answer"], allowed, before["inputs"])
    row["after_status"] = crew["status"] if crew else "missing"
    if crew is None:
        row["after_delivered"] = row["after_last_draft"] = None
    else:
        t = crew_texts(crew)
        row["after_delivered"] = (
            classify(t["delivered"], allowed, t["inputs"]) if t["delivered"] is not None else None
        )
        row["after_last_draft"] = (
            classify(t["last_draft"], allowed, t["inputs"]) if t["last_draft"] else None
        )
    return row


def add_r1(row: dict, q: dict, before: dict | None, crew: dict | None, check=r1) -> dict:
    """R1 for both systems (None where the system has no record). The before record is given the
    crew's shape (status, answer), so the same rubric code judges both."""
    row["before_r1"] = (
        check(q, {"status": before["status"], "answer": before["answer"]})[0] if before else None
    )
    row["after_r1"] = check(q, crew)[0] if crew else None
    return row


def r1_summary(rows: list[dict], key: str) -> dict:
    out = {}
    for name, part in (("all", rows), ("answerable", [r for r in rows if r["answerable"]])):
        judged = [r[key] for r in part if r.get(key) is not None]
        passed = sum(bool(x) for x in judged)
        out[name] = {"pass": passed, "of": len(judged), "ci95": wilson(passed, len(judged))}
    return out


def share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarize(rows: list[dict]) -> dict:
    """Per system: answers scored, figures and their classes, shares of all figures (descriptive),
    and answers with at least one unsupported figure with a Wilson 95% interval (bench/
    m7_halluc_rule.json). With R1 records, the R1 pass counts per system, all and answerable."""
    out = {}
    for system in SYSTEMS:
        scored = [r[system] for r in rows if r[system] is not None]
        totals: Counter[str] = Counter()
        for s in scored:
            totals.update({k: s[k] for k in ("figures", "failing", *CLASSES)})
        out[system] = {
            "answers_scored": len(scored),
            "answers_not_scored": len(rows) - len(scored),
            **{k: totals[k] for k in ("figures", "failing", *CLASSES)},
            "failing_share": share(totals["failing"], totals["figures"]),
            "unsupported_share": share(totals["unsupported"], totals["figures"]),
            "in_excerpts_share": share(totals["in_excerpts"], totals["figures"]),
            "answers_with_figures": sum(s["figures"] > 0 for s in scored),
            "answers_with_unsupported": (bad := sum(s["unsupported"] > 0 for s in scored)),
            # answers, not figures, are the unit: figures in one answer are not independent
            "answers_with_unsupported_ci95": wilson(bad, len(scored)),
        }
    statuses = Counter(r["after_status"] for r in rows)
    out["after_withheld"] = {"blocked": statuses["blocked"], "error": statuses["error"],
                             "questions": len(rows)}  # fmt: skip
    if any("before_r1" in r for r in rows):
        out["r1_asked_figures_stated"] = {
            "before": r1_summary(rows, "before_r1"),
            "after": r1_summary(rows, "after_r1"),
        }
    return out


# ---------------------------------------------------------------- command line


def before_path(split: str, tag: str) -> Path:
    return OUT_DIR / f"halluc_before_{split}_{tag}.jsonl"


def cmd_before(args: argparse.Namespace) -> dict:
    from filinglens.agents.tools import local_tools
    from filinglens.serve.backends import DailyQuota, GeminiBackend
    from filinglens.serve.router_inputs import GEMINI_MODEL

    questions = load_questions(args.split, allow_test=args.allow_test)
    tools = local_tools()  # compose Postgres + the API's int8 encoder; no reranker (FL-M5 had none)
    llm = GeminiBackend.from_env(GEMINI_MODEL, rpm=15, rpd=500)  # the API's client settings
    out = before_path(args.split, args.tag)
    used_before = DailyQuota(500).used()
    run = asyncio.run(run_before(questions, tools, llm, out, args.max_gemini_calls))
    return {
        "model": GEMINI_MODEL,
        "answers": str(out),
        "questions": len(questions),
        "max_gemini_calls": args.max_gemini_calls,
        **run,
        "quota_file_requests": {"before": used_before, "after": DailyQuota(500).used()},
    }


def cmd_report(args: argparse.Namespace) -> dict:
    from filinglens.agents.tools import local_tools

    questions = load_questions(args.split, allow_test=args.allow_test)
    before = {r["qid"]: r for r in read_jsonl(before_path(args.split, args.before_tag))}
    crew_file = AGENT_ANSWERS / f"answers_{args.split}_{args.after_tag}.jsonl"
    crew = {r["qid"]: r for r in read_jsonl(crew_file)}
    if not before or not crew:
        raise SystemExit(f"no answers: before {len(before)}, after {len(crew)} ({crew_file})")
    tools = local_tools()
    rows = []
    for q in questions:
        b, c = before.get(q["qid"]), crew.get(q["qid"])
        row = score_question(q, yardstick(financials(tools, q)), b, c)
        rows.append(add_r1(row, q, b, c))
    detail = OUT_DIR / f"halluc_rows_{args.split}.jsonl"
    detail.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return {
        "before_answers": str(before_path(args.split, args.before_tag)),
        "after_answers": str(crew_file),
        "rows": str(detail),
        "questions": len(questions),
        "summary": summarize(rows),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("before", help="FL-M5 /answer path on one split (Gemini)")
    b.add_argument("--split", choices=["dev", "test"], required=True)
    b.add_argument("--allow-test", action="store_true")
    b.add_argument("--tag", required=True)
    b.add_argument("--max-gemini-calls", type=int, required=True)
    r = sub.add_parser("report", help="score before and after with one yardstick (no Gemini)")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--allow-test", action="store_true")
    r.add_argument("--before-tag", required=True)
    r.add_argument("--after-tag", required=True)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    body = cmd_before(args) if args.command == "before" else cmd_report(args)
    record = {
        "command": " ".join(
            ["uv run --group api --group agents python -m filinglens.eval.hallucination"]
            + [shlex.quote(a) for a in argv]
        ),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    name = (
        f"halluc_before_{args.split}_{args.tag}.json"
        if args.command == "before"
        else f"halluc_{args.split}.json"
    )
    out = Path("bench") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
