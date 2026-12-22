"""Site gallery: the 30 FL-M6 test questions with the crew's answers (FL-M9 T12, spec M9.3).

Joins three records of the same run into site/src/data/gallery.json:
- the crew's answers (data/interim/agents/answers_test_test.jsonl, git-ignored): text, status and
  the filing URLs behind each citation;
- the scored sheet (bench/agent_score_test_test.csv): the rubric's R1-R5 and the scorer's notes;
- the run's totals (bench/agent_run_test_test.json): how many questions and which statuses.

Nothing is rerun or rewritten: a blocked answer stays blocked, with its draft marked as a draft.
The build stops if the records disagree (a missing question, a different answer text, a status
count that isn't the run's), so the page can't show answers from another run. Deterministic:
sorted by question id, sorted keys, no timestamp of its own.

    uv run python -m filinglens.app.gallery
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ANSWERS = Path("data/interim/agents/answers_test_test.jsonl")
SHEET = Path("bench/agent_score_test_test.csv")
RUN = Path("bench/agent_run_test_test.json")
OUT = Path("site/src/data/gallery.json")
ITEMS = ("R1", "R2", "R3", "R4", "R5")
EXCERPT = re.compile(r"\n\n(?=\[\d+\] )")


def numbered(blocks: list[str]) -> dict[str, str]:
    """'[F1] text' / '[12] text' blocks as {tag: text}."""
    out = {}
    for block in blocks:
        m = re.match(r"\[(F?\d+)\] (.*)", block, re.DOTALL)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def tag_order(tag: str) -> tuple[bool, int]:
    """Excerpts by number, then figures by number (F10 after F2)."""
    return tag.startswith("F"), int(tag.lstrip("F"))


def citations(rec: dict) -> list[dict]:
    """Every source the answer cites: its text as the writer saw it, and its filing links."""
    texts = numbered(EXCERPT.split(rec.get("excerpts") or "")) | numbered(rec["figure_lines"])
    out = []
    for tag in sorted(rec["citations"], key=tag_order):
        if tag not in texts:
            raise ValueError(f"{rec['qid']}: [{tag}] is cited but isn't in the answer's context")
        links = [
            {"fiscal_year": int(year), "url": url}
            for year, url in sorted(rec["citations"][tag].items())
            if url
        ]
        out.append({"tag": tag, "text": texts[tag], "links": links})
    return out


def gallery(answers: list[dict], sheet: list[dict], run: dict) -> dict:
    recs = {r["qid"]: r for r in answers}
    scored = {r["qid"]: r for r in sheet}
    if len(recs) != len(answers) or len(scored) != len(sheet):
        raise ValueError("a question id appears twice")
    if set(recs) != set(scored):
        raise ValueError(f"answers and sheet differ: {sorted(set(recs) ^ set(scored))}")
    status = Counter(r["status"] for r in answers)
    if len(recs) != run["questions"] or dict(status) != run["status"]:
        raise ValueError(f"the run has {run['questions']} {run['status']}, not {dict(status)}")
    items = []
    for qid in sorted(recs):
        rec, row = recs[qid], scored[qid]
        text = rec.get("answer") or rec.get("last_draft") or ""
        if text != row["answer"] or rec["status"] != row["status"]:
            raise ValueError(f"{qid}: the scored sheet holds a different answer")
        rubric = {}
        for item in ITEMS:
            if row[item] not in ("0", "1"):
                raise ValueError(f"{qid}: {item} isn't scored")
            rubric[item] = row[item] == "1"
        items.append(
            {
                "qid": qid,
                "template": row["template"],
                "answerable": row["answerable"] == "True",
                "question": row["question"],
                "status": rec["status"],
                "text": text,
                "problems": rec["problems"],
                "citations": citations(rec),
                "rubric": rubric,
                "success": all(rubric.values()),
                "note": row["note"],
            }
        )
    return {
        "gallery_version": 1,
        "run": {
            "source": str(RUN),
            "finished_utc": run["finished_utc"],
            "questions": run["questions"],
            "status": run["status"],
        },
        "questions": items,
    }


def main() -> None:
    answers = [json.loads(line) for line in ANSWERS.read_text().splitlines() if line]
    with SHEET.open(newline="") as f:
        sheet = list(csv.DictReader(f))
    doc = gallery(answers, sheet, json.loads(RUN.read_text()))
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    q = doc["questions"]
    print(
        json.dumps(
            {
                "file": str(OUT),
                "bytes": OUT.stat().st_size,
                "questions": len(q),
                "status": doc["run"]["status"],
                "success": sum(x["success"] for x in q),
                "citations": sum(len(x["citations"]) for x in q),
                "links": sum(len(c["links"]) for x in q for c in x["citations"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
