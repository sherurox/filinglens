"""Blind hand re-labeling of the silver risk paragraphs (FL-M8 T4; rule bench/m8_relabel_rule.json).

    uv run python -m filinglens.extract.hand_label sample          # gold/human/relabel_sample.json
    uv run python -m filinglens.extract.hand_label label --pass 1  # 33 paragraphs, by hand
    uv run python -m filinglens.extract.hand_label status          # counts and pass 2's start time

Blind by construction: load_views() reduces every row to VIEW_KEYS (company, sector, fiscal year,
heading, text) plus the bookkeeping it needs (split, text hash) the moment it is read, so no
silver field (category, severity, first-seen year, the check labeler's answers) can reach the
screen, the prompts or the label files. Pass 2 reads pass 1's timestamps only, for the 7-day gap,
never its labels; the two passes show the paragraphs in different orders.

Labels follow docs/LABELING_GUIDE.md v1.0: category (11 + not_a_risk), severity (none for
not_a_risk), unsure, note. Each label is confirmed, then appended; there is no going back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import textwrap
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from filinglens.extract.gold_set import GOLD, SPLITS, load_split

HUMAN = GOLD / "human"
SEED = "20261205"
SAMPLE_FRACTION = 0.10
MIN_GAP = timedelta(days=7)
GUIDE_VERSION = "1.0"
VIEW_KEYS = ("para_id", "ticker", "sector", "period_year", "heading", "text")
CATEGORIES = (
    "macro_market",
    "competition_demand",
    "regulatory_legal",
    "technology_cyber",
    "operations_supply",
    "financial_capital",
    "people",
    "health_pandemic",
    "climate_environment",
    "geopolitical_international",
    "strategy_corporate",
    "not_a_risk",
)
SEVERITIES = (1, 2, 3)
QUIT = object()  # ask_label's answer when the labeler types q


class Stop(Exception):
    """A pass can't run (no sample, pass 1 unfinished, the 7-day gap not over, text changed)."""


def sha_key(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_views(gold: Path = GOLD) -> dict[str, dict]:
    """para_id -> the shown fields + split + text_sha256; every silver field is dropped here."""
    views = {}
    for split in SPLITS:
        for row in load_split(split, gold, allow_test=True):  # rule: test rows are in scope
            view = {k: row[k] for k in VIEW_KEYS}
            views[row["para_id"]] = view | {"split": split, "text_sha256": row["text_sha256"]}
    return views


def draw_sample(para_ids: list[str], seed: str = SEED, fraction: float = SAMPLE_FRACTION) -> list:
    """The first ceil(fraction * n) para_ids by sha256(seed:para_id): random, and reproducible."""
    n = math.ceil(fraction * len(para_ids))
    return sorted(para_ids, key=lambda p: sha_key(seed, p))[:n]


def pass_order(para_ids: list[str], pass_no: int, seed: str = SEED) -> list[str]:
    return sorted(para_ids, key=lambda p: sha_key(seed, f"pass{pass_no}", p))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pass_path(human: Path, pass_no: int) -> Path:
    return human / f"relabel_pass{pass_no}.jsonl"


def write_sample(gold: Path = GOLD, human: Path = HUMAN) -> Path:
    """Writes the sample once; a rerun must reproduce it exactly or it stops."""
    views = load_views(gold)
    picked = draw_sample(sorted(views))
    rows = [{k: views[p][k] for k in ("para_id", "split", "text_sha256")} for p in picked]
    sample = {
        "rule": "bench/m8_relabel_rule.json",
        "seed": SEED,
        "population": len(views),
        "size": len(rows),
        "by_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
        "rows": rows,
    }
    path = human / "relabel_sample.json"
    text = json.dumps(sample, indent=2) + "\n"
    if path.exists() and path.read_text() != text:
        raise Stop(f"{path} exists and differs from a fresh draw: not overwriting it")
    human.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def earliest_pass2(pass1: list[dict]) -> datetime:
    last = max(datetime.fromisoformat(r["labeled_utc"]) for r in pass1)
    return last + MIN_GAP


def render(view: dict, i: int, n: int, width: int = 100) -> str:
    lines = [
        "",
        "=" * width,
        f"[{i}/{n}]  {view['ticker']}  ·  {view['sector']}  ·  fiscal {view['period_year']}",
        f"Heading (context only): {view['heading'] or '(none)'}",
        "",
        *textwrap.wrap(view["text"], width),
        "",
        "  ".join(f"{k:>2} {c}" for k, c in enumerate(CATEGORIES[:6], start=1)),
        "  ".join(f"{k:>2} {c}" for k, c in enumerate(CATEGORIES[6:], start=7)),
    ]
    return "\n".join(lines)


def _choose(ask: Callable[[str], str], prompt: str, valid: Mapping[str, object]):
    while True:
        answer = ask(prompt).strip().lower()
        if answer == "q":
            return QUIT
        if answer in valid:
            return valid[answer]


def ask_label(ask: Callable[[str], str]):
    """One label from the labeler, confirmed; QUIT if they type q at any choice."""
    by_key = {str(k): c for k, c in enumerate(CATEGORIES, start=1)} | {c: c for c in CATEGORIES}
    while True:
        category = _choose(ask, "category (1-12, q = stop): ", by_key)
        if category is QUIT:
            return QUIT
        severity = None
        if category != "not_a_risk":
            severity = _choose(ask, "severity (1 generic, 2 specific, 3 realized): ",
                               {str(s): s for s in SEVERITIES})  # fmt: skip
            if severity is QUIT:
                return QUIT
        unsure = _choose(ask, "unsure? [y/N]: ", {"y": True, "n": False, "": False})
        if unsure is QUIT:
            return QUIT
        note = ask("note (Enter for none): ").strip()
        label = {"category": category, "severity": severity, "unsure": unsure, "note": note}
        shown = f"{category}, severity {severity}, unsure {unsure}"
        shown += f", note {note!r}" if note else ""
        if _choose(ask, f"save {shown}? [Y/n]: ", {"y": True, "": True, "n": False}) is True:
            return label


def label_pass(
    pass_no: int,
    ask: Callable[[str], str] = input,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: Callable[[str], None] = print,
    gold: Path = GOLD,
    human: Path = HUMAN,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Runs (or resumes) one pass; returns how many paragraphs it labeled in this session."""
    sample_path = human / "relabel_sample.json"
    if not sample_path.exists():
        raise Stop("no sample yet: run `hand_label sample` first")
    sample = json.loads(sample_path.read_text())["rows"]
    if pass_no == 2:
        pass1 = read_jsonl(pass_path(human, 1))
        if len({r["para_id"] for r in pass1}) < len(sample):
            raise Stop("pass 1 isn't finished")
        start = earliest_pass2(pass1)
        if now() < start:
            raise Stop(f"pass 2 can start at {start.isoformat()} (7 days after pass 1)")
    elif pass_no != 1:
        raise Stop("pass must be 1 or 2")

    views = load_views(gold)
    for row in sample:
        if text_hash(views[row["para_id"]]["text"]) != row["text_sha256"]:
            raise Stop(f"text changed since the sample was drawn: {row['para_id']}")
    path = pass_path(human, pass_no)
    done = {r["para_id"] for r in read_jsonl(path)}
    order = pass_order([r["para_id"] for r in sample], pass_no)
    labeled = 0
    for i, para_id in enumerate(order, start=1):
        if para_id in done:
            continue
        out(render(views[para_id], i, len(order)))
        started = clock()
        label = ask_label(ask)
        if label is QUIT:
            total = len(done) + labeled
            out(f"\nstopped at {total} of {len(order)}; run the same command to go on.")
            return labeled
        row = {"para_id": para_id, "pass": pass_no, **label,
               "labeled_utc": now().isoformat(timespec="seconds"),
               "seconds": round(clock() - started, 1), "guide_version": GUIDE_VERSION}  # fmt: skip
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled += 1
    out(f"\npass {pass_no} complete: {len(done) + labeled} of {len(order)} labeled -> {path}")
    return labeled


def status(human: Path = HUMAN) -> dict:
    sample_path = human / "relabel_sample.json"
    size = json.loads(sample_path.read_text())["size"] if sample_path.exists() else None
    p1, p2 = (read_jsonl(pass_path(human, n)) for n in (1, 2))
    info = {"sample": size, "pass1": len(p1), "pass2": len(p2)}
    if size and len(p1) == size:
        info["pass2_earliest_utc"] = earliest_pass2(p1).isoformat()
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    lab = sub.add_parser("label")
    lab.add_argument("--pass", dest="pass_no", type=int, required=True, choices=(1, 2))
    sub.add_parser("status")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "sample":
            path = write_sample()
            sample = json.loads(path.read_text())
            print(json.dumps({k: v for k, v in sample.items() if k != "rows"}))
        elif args.cmd == "label":
            label_pass(args.pass_no)
        else:
            print(json.dumps(status()))
    except Stop as e:
        sys.exit(f"stopped: {e}")


if __name__ == "__main__":
    main()
