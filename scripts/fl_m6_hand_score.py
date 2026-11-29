"""Fill R3-R5 of an agent score sheet in the terminal, one question at a time (FL-M6 T10).

    uv run python scripts/fl_m6_hand_score.py --split test --tag test

Shows each row of bench/agent_score_<split>_<tag>.csv that still has an empty R3, R4 or R5 (the
question, the answer, its figure lines and the cited excerpts in full), asks for the three scores
and, for any 0, a one-line note (the rubric requires it). The sheet is rewritten after every row
(to a temporary file, then renamed), so the session can stop at any point and resume later; rows
already scored are skipped. Nothing else in the sheet changes. Rubric: docs/AGENT_RUBRIC.md.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

HAND = ("R3", "R4", "R5")
RUBRIC = (
    "R3 covers every part of the question | R4 faithful to the cited excerpts and figure lines | "
    "R5 no claim that nothing given supports. Judge only from what is shown."
)


def read(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def show(row: dict, i: int, n: int) -> None:
    bar = "=" * 100
    head = (
        f"[{i}/{n}] {row['qid']}  template={row['template']}  answerable={row['answerable']}  "
        f"status={row['status']}  R1={row['R1']}  R2={row['R2']}"
    )
    print(f"\n{bar}\n{head}")
    print(f"{bar}\nQUESTION: {row['question']}\n")
    print("ANSWER:\n" + textwrap.indent(row["answer"] or "(none)", "  ") + "\n")
    print("FIGURE LINES:\n" + textwrap.indent(row["figure_lines"] or "(none)", "  ") + "\n")
    print("CITED EXCERPTS:\n" + textwrap.indent(row["cited_excerpts"] or "(none)", "  ") + "\n")
    if row.get("risk_evidence"):
        print("REFERENCE RISK EVIDENCE:\n" + textwrap.indent(row["risk_evidence"], "  ") + "\n")
    print(RUBRIC)


def ask(row: dict) -> bool:
    """Fill the row; False if the user quits."""
    while True:
        got = input("R3 R4 R5 as three digits (e.g. 1 1 0), s = skip, q = quit: ").split()
        if got == ["q"]:
            return False
        if got == ["s"]:
            return True
        if len(got) == 3 and all(x in ("0", "1") for x in got):
            break
        print("  three values, each 0 or 1")
    for k, v in zip(HAND, got, strict=True):
        row[k] = v
    prompt = "note (required for a 0): " if "0" in got else "note (optional, Enter to skip): "
    note = input(prompt).strip()
    while "0" in got and not note:
        note = input("  a 0 needs a one-line note: ").strip()
    row["note"] = note
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    path = Path(f"bench/agent_score_{args.split}_{args.tag}.csv")
    fields, rows = read(path)
    todo = [r for r in rows if any(r[k] not in ("0", "1") for k in HAND)]
    print(f"{path}: {len(rows) - len(todo)} of {len(rows)} rows already scored")
    for i, row in enumerate(todo, start=1):
        show(row, i, len(todo))
        if not ask(row):
            break
        write(path, fields, rows)
    left = sum(any(r[k] not in ("0", "1") for k in HAND) for r in rows)
    print(f"{left} rows still to score" if left else "all rows scored: run `score totals`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
