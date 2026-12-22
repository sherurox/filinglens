"""Hand-check of the committed entity pairs (FL-M8 T7; rule bench/m8_entity_hand_rule.json).

    uv run python -m filinglens.extract.entity_hand check --checker author   # 102 pairs, by hand
    uv run python -m filinglens.extract.entity_hand status
    uv run python -m filinglens.extract.entity_hand score   # -> bench/entity_hand_precision.json

Each pair is a name a filer wrote in FSDS sub.txt (with the filer's CIK) and the company the
FL-M2 resolver matched it to. The checker sees both names, both CIKs and their EDGAR pages, but
not the automatic verdict (`correct`), the method, the score or the margin; view() drops them at
load time. Two questions per pair: same registrant, and same company (renames and successor
registrants count). Verdicts are confirmed, then appended; there is no going back.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist

PAIRS = Path("bench/entity_pairs_100.csv")
VERDICTS = Path("gold/human/entity_hand.jsonl")
OUT = Path("bench/entity_hand_precision.json")
RULE = "bench/m8_entity_hand_rule.json"
SEED = "20261205"
EDGAR = "https://www.sec.gov/edgar/browse/?CIK={cik}"
VIEW_KEYS = ("pair_id", "sample", "query", "gold_cik", "pred_cik", "matched_name")
CHECKERS = ("author", "volunteer")
QUIT = object()


class Stop(Exception):
    """The check can't run or score (missing file, unknown pair, incomplete verdicts)."""


def pair_id(row: dict) -> str:
    raw = "|".join((row["sample"], row["query"], row["gold_cik"], row["pred_cik"]))
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def load_rows(path: Path = PAIRS) -> list[dict]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["pair_id"] = pair_id(row)
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise Stop(f"duplicate pairs in {path}")
    return rows


def view(row: dict) -> dict:
    """What the checker may see: the automatic verdict, method, score and margin are dropped."""
    return {k: row[k] for k in VIEW_KEYS}


def check_order(views: list[dict], seed: str = SEED) -> list[dict]:
    key = lambda v: hashlib.sha256(f"{seed}:entity:{v['pair_id']}".encode()).hexdigest()  # noqa: E731
    return sorted(views, key=key)


def wilson(k: int, n: int, level: float = 0.95) -> list[float]:
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def render(v: dict, i: int, n: int, width: int = 100) -> str:
    return "\n".join([
        "", "=" * width, f"[{i}/{n}]",
        f"  Name as filed:  {v['query']}",
        f"  Filer CIK:      {v['gold_cik']:>10}   {EDGAR.format(cik=v['gold_cik'])}",
        f"  Matched CIK:    {v['pred_cik']:>10}   {EDGAR.format(cik=v['pred_cik'])}",
        f"  Matched name:   {v['matched_name']}",
        "",
    ])  # fmt: skip


def _choose(ask: Callable[[str], str], prompt: str, valid: Mapping[str, object]):
    while True:
        answer = ask(prompt).strip().lower()
        if answer == "q":
            return QUIT
        if answer in valid:
            return valid[answer]


def ask_verdict(ask: Callable[[str], str]):
    yes_no = {"y": True, "n": False}
    while True:
        registrant = _choose(ask, "same registrant? [y/n, q = stop]: ", yes_no)
        if registrant is QUIT:
            return QUIT
        company = _choose(ask, "same company (renames / successors count)? [y/n]: ", yes_no)
        if company is QUIT:
            return QUIT
        unsure = _choose(ask, "unsure? [y/N]: ", {"y": True, "n": False, "": False})
        if unsure is QUIT:
            return QUIT
        note = ask("evidence note (Enter for none): ").strip()
        verdict = {"registrant": registrant, "company": company, "unsure": unsure, "note": note}
        shown = f"registrant {registrant}, company {company}, unsure {unsure}"
        if _choose(ask, f"save {shown}? [Y/n]: ", {"y": True, "": True, "n": False}) is True:
            return verdict


def run_check(
    checker: str,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    pairs: Path = PAIRS,
    verdicts: Path = VERDICTS,
) -> int:
    if checker not in CHECKERS:
        raise Stop(f"checker must be one of {CHECKERS}")
    order = check_order([view(r) for r in load_rows(pairs)])
    done = {r["pair_id"] for r in read_jsonl(verdicts)}
    checked = 0
    for i, v in enumerate(order, start=1):
        if v["pair_id"] in done:
            continue
        out(render(v, i, len(order)))
        verdict = ask_verdict(ask)
        if verdict is QUIT:
            out(f"\nstopped at {len(done) + checked} of {len(order)}; rerun to go on.")
            return checked
        row = {"pair_id": v["pair_id"], "sample": v["sample"], "query": v["query"],
               "gold_cik": v["gold_cik"], "pred_cik": v["pred_cik"], **verdict,
               "checker": checker, "checked_utc": now().isoformat(timespec="seconds")}  # fmt: skip
        verdicts.parent.mkdir(parents=True, exist_ok=True)
        with verdicts.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        checked += 1
    out(f"\ncheck complete: {len(done) + checked} of {len(order)} -> {verdicts}")
    return checked


def _block(rows: list[dict], by_id: dict[str, dict]) -> dict:
    n = len(rows)
    auto = [by_id[r["pair_id"]]["correct"] == "True" for r in rows]
    reg = [r["registrant"] for r in rows]
    comp = [r["company"] for r in rows]
    table = {
        f"hand_{h}_cik_{c}": sum(1 for x, y in zip(reg, auto, strict=True) if (x, y) == (h, c))
        for h in (True, False)
        for c in (True, False)
    }  # fmt: skip
    differ = [
        {"query": r["query"], "gold_cik": r["gold_cik"], "pred_cik": r["pred_cik"],
         "hand_registrant": r["registrant"], "hand_company": r["company"], "cik_correct": a,
         "note": r["note"]}
        for r, a in zip(rows, auto, strict=True)
        if r["registrant"] != a or r["company"] != a
    ]  # fmt: skip
    return {
        "pairs": n,
        "cik_check": {"correct": sum(auto), "precision": round(sum(auto) / n, 4),
                      "wilson_ci95": wilson(sum(auto), n)},
        "hand_registrant": {"yes": sum(reg), "precision": round(sum(reg) / n, 4),
                            "wilson_ci95": wilson(sum(reg), n)},
        "hand_company": {"yes": sum(comp), "precision": round(sum(comp) / n, 4),
                         "wilson_ci95": wilson(sum(comp), n)},
        "registrant_vs_cik": table,
        "unsure": {"any": sum(r["unsure"] for r in rows)},
        "differences": differ,
    }  # fmt: skip


def score(pairs: Path = PAIRS, verdicts: Path = VERDICTS, out_path: Path = OUT) -> dict:
    rows = load_rows(pairs)
    by_id = {r["pair_id"]: r for r in rows}
    got = read_jsonl(verdicts)
    if {r["pair_id"] for r in got} != set(by_id) or len(got) != len(rows):
        raise Stop(f"need exactly one verdict per pair: {len(got)} verdicts for {len(rows)} pairs")
    times = sorted(r["checked_utc"] for r in got)
    result = {
        "command": "python -m filinglens.extract.entity_hand score",
        "rule": RULE,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "pairs_file": str(pairs),
        "verdicts_file": str(verdicts),
        "checkers": sorted({r["checker"] for r in got}),
        "checked_from_utc": times[0],
        "checked_to_utc": times[-1],
        "all_matches": _block([r for r in got if r["sample"] == "all_matches"], by_id),
        "non_exact_matches": _block([r for r in got if r["sample"] == "non_exact_matches"], by_id),
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    chk = sub.add_parser("check")
    chk.add_argument("--checker", required=True, choices=CHECKERS)
    sub.add_parser("status")
    sub.add_parser("score")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "check":
            run_check(args.checker)
        elif args.cmd == "status":
            got = read_jsonl(VERDICTS)
            print(json.dumps({"pairs": len(load_rows()), "checked": len(got)}))
        else:
            r = score()
            brief = {k: {kk: r[k][kk] for kk in ("pairs", "cik_check", "hand_registrant",
                                                  "hand_company", "registrant_vs_cik")}
                     for k in ("all_matches", "non_exact_matches")}  # fmt: skip
            print(json.dumps(brief, indent=2))
    except Stop as e:
        sys.exit(f"stopped: {e}")


if __name__ == "__main__":
    main()
