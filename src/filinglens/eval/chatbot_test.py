"""The figure questions, asked to a general chatbot by hand (FL-M10 T14).

The rule is bench/m10_chatbot_rule.json, committed before the first question. A person asks each
question in a new temporary chat; this script only carries text through the clipboard and saves it.
It never talks to the chatbot.

ask: for each question not answered yet, puts the question on the Windows clipboard, waits until
the person has copied the chatbot's answer, reads the clipboard, and appends one line to
bench/chatgpt_answers.jsonl. Stop with q at any time; the same command goes on where it stopped.

score: applies the crew's R1 (agents.score.r1) to every saved answer and writes
bench/chatgpt_score.json. bench/chatgpt_review.json may hold {"test-0xx": "reason"} for a failed
answer that the review rule turns into a pass.

    uv run python -m filinglens.eval.chatbot_test ask --model "GPT-x (Free plan)"
    uv run python -m filinglens.eval.chatbot_test score
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from filinglens.agents.questions import load_questions
from filinglens.agents.score import r1, wilson

ANSWERS = Path("bench/chatgpt_answers.jsonl")
REVIEW = Path("bench/chatgpt_review.json")
SCORE = Path("bench/chatgpt_score.json")
CREW = Path("bench/halluc_test.json")
MIN_CHARS = 40  # shorter than this is almost surely not a copied answer

SHORT_UNITS = {"b": "billion", "bn": "billion", "m": "million", "mm": "million"}


def clean(text: str) -> str:
    """Even out how numbers are written, and nothing else (the rule's clean_up)."""
    text = text.replace("**", "").replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(
        r"(?<=\d)\s?(bn|mm|b|m)\b",
        lambda m: " " + SHORT_UNITS[m.group(1).lower()],
        text,
        flags=re.IGNORECASE,
    )


def read_answers(path: Path = ANSWERS) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["qid"]: r for r in rows}


def answerable() -> list[dict]:
    return [q for q in load_questions("test", allow_test=True) if q["answerable"]]


def to_clipboard(text: str) -> None:
    subprocess.run(["clip.exe"], input=text.encode("ascii"), check=True)


def from_clipboard() -> str:
    command = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command], capture_output=True, check=True
    )
    return done.stdout.decode("utf-8").replace("\r\n", "\n").strip()


def ask(
    questions: list[dict],
    model: str,
    path: Path = ANSWERS,
    put: Callable[[str], None] = to_clipboard,
    take: Callable[[], str] = from_clipboard,
    wait: Callable[[str], str] = input,
) -> int:
    """Save one answer for each question that has none. Returns how many were saved now."""
    done, saved = read_answers(path), 0
    seen = {r["answer"] for r in done.values()}
    for q in questions:
        if q["qid"] in done:
            continue
        put(q["question"])
        print(f"\n{q['qid']} ({len(done) + saved + 1} of {len(questions)}) is on the clipboard:")
        print(f"  {q['question']}")
        while True:
            if wait("New temporary chat, paste, Copy the answer, then Enter (q stops): ") == "q":
                return saved
            answer = take()
            if answer == q["question"] or len(answer) < MIN_CHARS:
                print("  The clipboard holds no answer yet. Press Copy under the answer.")
            elif answer in seen:
                print("  That is the answer to an earlier question. Copy the new one.")
            else:
                break
        row = {
            "qid": q["qid"],
            "asked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": model,
            "answer": answer,
        }
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        seen.add(answer)
        saved += 1
        print(f"  saved ({len(answer)} characters)")
    return saved


def score(questions: list[dict], answers: dict[str, dict], review: dict[str, str]) -> dict:
    rows = []
    for q in questions:
        a = answers.get(q["qid"])
        if a is None:
            continue
        ok, missing = r1(q, {"status": "answered", "answer": clean(a["answer"])})
        rows.append(
            {
                "qid": q["qid"],
                "template": q["template"],
                "auto": ok,
                "missing": missing,
                "review": None if ok else review.get(q["qid"]),
                "pass": ok or q["qid"] in review,
                "sec_link": "sec.gov/" in a["answer"],
                "any_link": bool(re.search(r"https?://", a["answer"])),
            }
        )
    passed, n = sum(r["pass"] for r in rows), len(rows)
    return {
        "questions": len(questions),
        "answered": n,
        "models": sorted({a["model"] for a in answers.values()}),
        "asked_figures_given": {"pass": passed, "of": n, "ci95": wilson(passed, n)},
        "changed_by_review": sum(r["review"] is not None for r in rows),
        "with_sec_link": sum(r["sec_link"] for r in rows),
        "with_any_link": sum(r["any_link"] for r in rows),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Figure questions asked to a chatbot by hand")
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask", help="carry questions and answers through the clipboard")
    a.add_argument("--model", required=True, help="model and plan, as the page shows them")
    sub.add_parser("score", help="score the saved answers")
    args = parser.parse_args(argv)
    questions = answerable()
    if args.command == "ask":
        saved = ask(questions, args.model)
        print(f"\n{saved} saved now, {len(read_answers())} of {len(questions)} in {ANSWERS}")
        return
    review = json.loads(REVIEW.read_text()) if REVIEW.is_file() else {}
    result = score(questions, read_answers(), review)
    crew = json.loads(CREW.read_text())["summary"]["r1_asked_figures_stated"]["after"]
    record = {
        "command": "uv run python -m filinglens.eval.chatbot_test score",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "rule": "bench/m10_chatbot_rule.json",
        "crew_same_questions": crew["answerable"],
        **result,
    }
    SCORE.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}, indent=2))
    for r in result["rows"]:
        if not r["auto"]:
            print(f"{r['qid']}: {'; '.join(r['missing'])} | review: {r['review']}")


if __name__ == "__main__":
    main()
