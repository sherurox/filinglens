"""Fill R3-R5 of an agent score sheet in the terminal, one question at a time (FL-M6 T10).

    uv run python scripts/fl_m6_hand_score.py --split test --tag test

Shows each row of bench/agent_score_<split>_<tag>.csv that still has an empty R3, R4 or R5 (the
question, the answer, its figure lines and the cited excerpts in full), asks for the three scores
and, for any 0, a one-line note (the rubric requires it). The sheet is rewritten after every row
(to a temporary file, then renamed), so the session can stop at any point and resume later; rows
already scored are skipped. Nothing else in the sheet changes. Rubric: docs/AGENT_RUBRIC.md.
If the sheet has suggested_R3/R4/R5 columns (a reviewer's suggestions), each is shown with its
note and the evidence checked; Enter accepts it, three digits override it.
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


PARTS = {  # what "every part" of each template's question is (R3), from the question wording
    "risk_change_metric": [
        "how the named risk disclosure changed (or stayed the same) between the two years",
        "the asked metric (revenue or operating margin) for both years, or its change",
    ],
    "metric_margin_risk": [
        "revenue",
        "operating income",
        "the operating margin",
        "what that year's 10-K says about the named risk",
    ],
    "peer_compare": [
        "both companies' net margins (compared)",
        "how EACH company's 10-K describes the named risk",
    ],
    "growth": ["the revenue growth percentage", "what the later year's 10-K says about the risk"],
    "missing_data": [
        "says the missing figure is not available and states no value for it",
        "answers the other parts of the question",
    ],
}
WIDTH = 100


def wrap(text: str, indent: str = "  ") -> str:
    paras = [p for p in (text or "(none)").split("\n") if p.strip()]
    return "\n".join(
        textwrap.fill(p, WIDTH, initial_indent=indent, subsequent_indent=indent) for p in paras
    )


def excerpts(row: dict) -> dict[str, str]:
    """Cited excerpts by number: '[4] FIVE 10-K, ...' blocks separated by blank lines."""
    out = {}
    for block in (row.get("cited_excerpts") or "").split("\n\n"):
        block = block.strip()
        if block.startswith("[") and "]" in block:
            out[block[1 : block.index("]")]] = block
    return out


def show(row: dict, i: int, n: int) -> None:
    bar = "=" * WIDTH
    head = (
        f"[{i}/{n}] {row['qid']}  template={row['template']}  answerable={row['answerable']}  "
        f"status={row['status']}  R1={row['R1']}  R2={row['R2']}"
    )
    print(f"\n{bar}\n{head}\n{bar}")
    print("QUESTION:\n" + wrap(row["question"]))
    print("\nR3 checklist (does the answer cover each?):")
    for part in PARTS.get(row["template"], ["every part of the question"]):
        print(f"  [ ] {part}")
    print("\nANSWER:\n" + wrap(row["answer"]))
    lines = list(dict.fromkeys((row["figure_lines"] or "").splitlines()))
    print("\nFIGURE LINES:\n" + wrap("\n".join(lines)))
    print("\nCITED EXCERPTS (type  e 4  to read [4];  e  for all):")
    for num, block in excerpts(row).items():
        print(f"  [{num}] " + textwrap.shorten(block.split("] ", 1)[-1], WIDTH - 8))
    print("\n" + wrap(RUBRIC, ""))


def suggestion(row: dict) -> str | None:
    """The suggested digits (from the suggested_* columns), if the sheet has them."""
    digits = [row.get(f"suggested_{k}", "") for k in HAND]
    return " ".join(digits) if all(d in ("0", "1") for d in digits) else None


def ask(row: dict) -> bool:
    """Fill the row; False if the user quits. With a suggestion, Enter accepts it."""
    found = excerpts(row)
    suggested = suggestion(row)
    if suggested:
        print(f"\nSUGGESTED (by {row.get('suggested_by') or 'the review file'}): {suggested}")
        if row.get("suggested_note"):
            print(wrap("note: " + row["suggested_note"]))
        if row.get("suggested_evidence"):
            print(wrap("checked: " + row["suggested_evidence"]))
    hint = "Enter = accept suggestion | " if suggested else ""
    while True:
        got = input(f"{hint}scores e.g. 1 1 0 | e N = read excerpt N | e = all | s | q: ").split()
        if not got and suggested:
            got, note = suggested.split(), row.get("suggested_note", "")
            break
        if got == ["q"]:
            return False
        if got == ["s"]:
            return True
        if got and got[0] == "e":
            nums = got[1:] or list(found)
            for num in nums:
                print("\n" + wrap(found.get(num.strip("[]"), f"no cited excerpt [{num}]")) + "\n")
            continue
        if len(got) == 3 and all(x in ("0", "1") for x in got):
            note = None
            break
        print("  three values, each 0 or 1 (or e / s / q)")
    if note is None:
        prompt = "note (required for a 0): " if "0" in got else "note (optional, Enter to skip): "
        note = input(prompt).strip()
        while "0" in got and not note:
            note = input("  a 0 needs a one-line note: ").strip()
    for k, v in zip(HAND, got, strict=True):
        row[k] = v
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
