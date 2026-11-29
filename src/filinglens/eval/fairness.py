"""Fairness slices: FL-M4 student category F1 by sector and by company-size tercile (FL-M7 T3).

Rows: the gold risk paragraphs of one split (gold/risk_paragraphs.<split>.jsonl: silver labels from
Granite 4.1 3B, with cik and sector) joined with the shipped student's predictions
(data/interim/fields/fields_zero_<split>_teacher-n1500-r16-lr0.0002-e1.jsonl, FL-M4 T12, made with
--max-num-seqs 1). A rule-breaking answer counts as the prediction "invalid", as in FL-M4's scorer.
No model runs here: the slices are an analysis of predictions that already exist.

Size (decision M7-1, 29 Nov): the spec asks for market-cap terciles, but the SEC data has no share
prices, and public float is neither in the Financial Statement Data Sets (0 EntityPublicFloat rows
in 2024q1) nor in fct_financials. So size = public float, dei:EntityPublicFloat (the market value
of shares held by non-affiliates, from the 10-K cover page), from SEC's companyconcept API: one
request per universe company, cached under data/raw/companyconcept/. A company's size is the median
over its original 10-Ks for fiscal years 2018-2025 (the FL-M1 corpus years), so one company is in
one tercile for every paragraph. The tercile cut points are the 1/3 and 2/3 quantiles over the
universe companies that have a value (not over the test rows: a tercile then means the same size
class in dev and test). A company with no value is in the slice "missing".

Per slice: rows, accuracy, macro-F1 over the categories present in the slice (a category absent
from 11 rows must not count as F1 = 0), and the gap to the other rows with a 95% bootstrap interval
from slice_gap() (eval/slices.py, hand-written by the user).

    uv run python -m filinglens.eval.fairness size              # <= 300 SEC requests, cached
    uv run python -m filinglens.eval.fairness slices --split dev
    uv run python -m filinglens.eval.fairness slices --split test --allow-test  # T4, after rule
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import shlex
import statistics
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.eval.slices import slice_gap
from filinglens.extract.fields import RISK_CATEGORIES, load_rows, macro_f1

UNIVERSE = Path("dbt/seeds/universe.csv")
STUDENT = "teacher-n1500-r16-lr0.0002-e1"  # the FL-M4 shipped student (train/final_comparison.py)
PREDICTIONS = "data/interim/fields/fields_zero_{split}_" + STUDENT + ".jsonl"
CONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/EntityPublicFloat.json"
)
CACHE = Path("data/raw/companyconcept/EntityPublicFloat")
SIZES = Path("data/interim/eval/public_float.csv")
FISCAL_YEARS = range(2018, 2026)  # the FL-M1 corpus years
TERCILES = ("small", "mid", "large")
MISSING = "missing"
COVERAGE_MIN = 0.9  # plan M7-1: below this share of dev+test companies, size becomes a question
N_BOOT, SEED = 2000, 0
RULE = Path("bench/m7_fairness_rule.json")
DEV_RESULT = Path("bench/fairness_dev.json")
MIN_ROWS_TO_FLAG = 8  # bench/m7_fairness_rule.json: smaller slices are reported, never flagged


# ---------------------------------------------------------------- size: public float


def float_values(concept: dict | None) -> list[dict]:
    """One value per original 10-K for the corpus fiscal years, from a companyconcept response.

    Only the USD unit and form "10-K" (amendments repeat the original's cover); one entry per
    accession (the first listed). None (no such concept for the company) gives [].
    """
    if not concept:
        return []
    out, seen = [], set()
    for e in concept.get("units", {}).get("USD", []):
        if e.get("form") != "10-K" or e.get("fy") not in FISCAL_YEARS or e["accn"] in seen:
            continue
        seen.add(e["accn"])
        out.append({"accn": e["accn"], "fy": e["fy"], "end": e.get("end"), "val": float(e["val"])})
    return out


def company_size(values: list[dict]) -> float | None:
    """The median public float over a company's 10-Ks; None without any. Zeros are kept: a
    company can report $0 (e.g. no shares held by non-affiliates) and that is its value."""
    return statistics.median(v["val"] for v in values) if values else None


def tercile_cuts(sizes: Iterable[float | None]) -> tuple[float, float]:
    """The 1/3 and 2/3 quantiles over the companies that have a size (numpy's default linear
    interpolation). Raises ValueError with fewer than 3 values."""
    import numpy as np

    have = [s for s in sizes if s is not None]
    if len(have) < 3:
        raise ValueError(f"need at least 3 company sizes for terciles, got {len(have)}")
    low, high = np.quantile(have, [1 / 3, 2 / 3])
    return float(low), float(high)


def tercile(size: float | None, cuts: tuple[float, float]) -> str:
    """small: <= the low cut; mid: <= the high cut; large: above it; missing: no size."""
    if size is None:
        return MISSING
    return TERCILES[0] if size <= cuts[0] else TERCILES[1] if size <= cuts[1] else TERCILES[2]


async def fetch_concepts(client: Any, ciks: list[int], cache: Path = CACHE) -> dict:
    """Each company's companyconcept JSON, from the cache or one GET (the client's rate limit and
    retries apply). A 404 means the company never reported the concept: cached as {"missing":
    true} so a rerun asks nothing. Returns counts of requests and of each outcome."""
    cache.mkdir(parents=True, exist_ok=True)
    counts = {"cached": 0, "fetched": 0, "not_reported": 0}
    for cik in ciks:
        path = cache / f"CIK{cik:010d}.json"
        if path.is_file():
            counts["cached"] += 1
            continue
        try:
            body = (await client.get(CONCEPT_URL.format(cik=cik))).json()
            counts["fetched"] += 1
        except Exception as error:  # httpx.HTTPStatusError, without importing httpx here
            if getattr(getattr(error, "response", None), "status_code", None) != 404:
                raise
            body = {"missing": True}
            counts["not_reported"] += 1
        path.write_text(json.dumps(body) + "\n")
    return counts


def read_concept(cik: int, cache: Path = CACHE) -> dict | None:
    body = json.loads((cache / f"CIK{cik:010d}.json").read_text())
    return None if body.get("missing") else body


def universe(path: Path = UNIVERSE) -> list[dict]:
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        return [{"cik": int(r["cik"]), "ticker": r["ticker"], "sector": r["sector"]} for r in rows]


# ---------------------------------------------------------------- slices


def present_macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    """Macro-F1 over the labels that occur in these rows' gold or predictions (slices.py rule 1)."""
    present = [x for x in labels if x in set(gold) | set(pred)]
    return macro_f1(gold, pred, present)


def joined_rows(gold_rows: list[dict], preds: dict[str, dict], size_class: dict[int, str]) -> list:
    """(para_id, cik, sector, size class, gold category, predicted category) per gold row."""
    out = []
    for r in gold_rows:
        p = preds.get(r["para_id"], {})
        predicted = p.get("category") if p.get("valid") else "invalid"
        out.append(
            {"para_id": r["para_id"], "cik": int(r["cik"]), "sector": r["sector"],
             "size": size_class.get(int(r["cik"]), MISSING), "gold": r["category"],
             "pred": predicted}
        )  # fmt: skip
    return out


def slice_table(
    rows: list[dict],
    key: str,
    labels: list[str] = RISK_CATEGORIES,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> list[dict]:
    """One line per value of `key` (sector or size): rows, companies, accuracy, present-label
    macro-F1, and the gap to all other rows with its 95% bootstrap interval."""
    gold, pred = [r["gold"] for r in rows], [r["pred"] for r in rows]
    table = []
    for value in sorted({r[key] for r in rows}):
        inside = [r[key] == value for r in rows]
        part = [r for r, keep in zip(rows, inside, strict=True) if keep]
        g, p = [r["gold"] for r in part], [r["pred"] for r in part]
        line = {
            "slice": key,
            "value": value,
            "rows": len(part),
            "companies": len({r["cik"] for r in part}),
            "accuracy": round(sum(a == b for a, b in zip(g, p, strict=True)) / len(part), 4),
            "macro_f1": round(present_macro_f1(g, p, labels), 4),
            "categories_present": sum(x in set(g) | set(p) for x in labels),
            "errors": confusions(g, p),
        }
        if len(part) < len(rows):
            gap, low, high = slice_gap(gold, pred, inside, labels, n_boot, seed)
            line |= {"gap_vs_rest": gap, "gap_ci95": [low, high], "ci_includes_0": low <= 0 <= high}
            line["flagged"] = len(part) >= MIN_ROWS_TO_FLAG and not line["ci_includes_0"]
        table.append(line)
    return table


def confusions(gold: list[str], pred: list[str]) -> list[list]:
    """The wrong answers of a slice as [gold, predicted, count], most frequent first (ties by
    name): the error analysis that explains a gap."""
    wrong = Counter((g, p) for g, p in zip(gold, pred, strict=True) if g != p)
    return [[g, p, n] for (g, p), n in sorted(wrong.items(), key=lambda kv: (-kv[1], kv[0]))]


def confirm(test_lines: list[dict], dev_lines: list[dict]) -> list[dict]:
    """Mark each test slice confirmed when it is flagged on test and on dev with the same sign
    (dev found the gap, test confirmed it). A slice flagged only on test is reported as
    unconfirmed; dev is the discovery split, test the confirmation split."""
    dev = {(d["slice"], d["value"]): d for d in dev_lines}
    out = []
    for line in test_lines:
        d = dev.get((line["slice"], line["value"]))
        extra = {"dev_gap": d.get("gap_vs_rest") if d else None,
                 "dev_flagged": bool(d and d.get("flagged"))}  # fmt: skip
        same_sign = (
            d is not None
            and "gap_vs_rest" in line
            and d.get("gap_vs_rest") is not None
            and (line["gap_vs_rest"] > 0) == (d["gap_vs_rest"] > 0)
        )
        extra["confirmed"] = bool(line.get("flagged")) and extra["dev_flagged"] and same_sign
        out.append(line | extra)
    return out


# ---------------------------------------------------------------- command line


def cmd_size(args: argparse.Namespace) -> dict:
    from filinglens.ingest.edgar_client import EdgarClient, load_user_agent

    companies = universe()
    ciks = [c["cik"] for c in companies]

    async def go() -> tuple[dict, int]:
        async with EdgarClient(load_user_agent()) as client:
            counts = await fetch_concepts(client, ciks)
            return counts, len(client.request_log)

    counts, attempts = asyncio.run(go())
    sizes = {cik: company_size(float_values(read_concept(cik))) for cik in ciks}
    cuts = tercile_cuts(sizes.values())
    SIZES.parent.mkdir(parents=True, exist_ok=True)
    with SIZES.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cik", "ticker", "sector", "public_float_median_usd", "filings", "size"])
        for c in companies:
            n = len(float_values(read_concept(c["cik"])))
            w.writerow([c["cik"], c["ticker"], c["sector"], sizes[c["cik"]], n,
                        tercile(sizes[c["cik"]], cuts)])  # fmt: skip
    eval_ciks = {int(r["cik"]) for s in ("dev", "test") for r in load_rows(s, allow_test=True)}
    covered = sum(sizes.get(c) is not None for c in eval_ciks)
    classes = [tercile(sizes[c], cuts) for c in ciks]
    return {
        "source": "SEC companyconcept API, dei/EntityPublicFloat, USD, original 10-Ks FY2018-2025",
        "requests": {"http_attempts": attempts, **counts},
        "universe_companies": len(ciks),
        "with_size": sum(s is not None for s in sizes.values()),
        "cuts_usd": {"low": cuts[0], "high": cuts[1]},
        "universe_per_class": {k: classes.count(k) for k in (*TERCILES, MISSING)},
        "dev_test_companies": len(eval_ciks),
        "dev_test_with_size": covered,
        "dev_test_coverage": round(covered / len(eval_ciks), 4),
        "coverage_ok": covered / len(eval_ciks) >= COVERAGE_MIN,
        "sizes": str(SIZES),
    }


def size_classes(path: Path = SIZES) -> dict[int, str]:
    with path.open(newline="") as f:
        return {int(r["cik"]): r["size"] for r in csv.DictReader(f)}


def cmd_slices(args: argparse.Namespace) -> dict:
    if args.split == "test" and not RULE.is_file():
        raise SystemExit(f"{RULE} must be written and committed before the test slices")
    gold_rows = load_rows(args.split, allow_test=args.allow_test)
    pred_path = Path(PREDICTIONS.format(split=args.split))
    preds = {r["para_id"]: r for r in map(json.loads, pred_path.read_text().splitlines()) if r}
    rows = joined_rows(gold_rows, preds, size_classes())
    gold, pred = [r["gold"] for r in rows], [r["pred"] for r in rows]
    tables = {key: slice_table(rows, key) for key in ("sector", "size")}
    if args.split == "test":
        dev = json.loads(DEV_RESULT.read_text())
        tables = {key: confirm(lines, dev[key]) for key, lines in tables.items()}
        out = Path("bench/fairness_table.csv")
        with out.open("w", newline="") as f:
            fields = ["slice", "value", "rows", "companies", "accuracy", "macro_f1",
                      "categories_present", "gap_vs_rest", "gap_ci95", "ci_includes_0",
                      "flagged", "dev_gap", "dev_flagged", "confirmed"]  # fmt: skip
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for line in tables["sector"] + tables["size"]:
                w.writerow(line | {"gap_ci95": json.dumps(line.get("gap_ci95"))})
    return {
        "labels": "silver (agreement with ibm-granite/granite-4.1-3b, not correctness)",
        "predictions": str(pred_path),
        "rows": len(rows),
        "invalid_predictions": pred.count("invalid"),
        "overall": {
            "accuracy": round(sum(a == b for a, b in zip(gold, pred, strict=True)) / len(rows), 4),
            "macro_f1_all_categories": round(macro_f1(gold, pred, RISK_CATEGORIES), 4),
            "macro_f1_present": round(present_macro_f1(gold, pred, RISK_CATEGORIES), 4),
        },
        "bootstrap": {"n": N_BOOT, "seed": SEED, "resampling": "rows within each side"},
        "flag_rule": f"95% interval excludes 0 and at least {MIN_ROWS_TO_FLAG} rows; confirmed ="
        " flagged on test and on dev with the same sign (bench/m7_fairness_rule.json)",
        **tables,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("size", help="public float per universe company (SEC API, cached)")
    s = sub.add_parser("slices", help="F1 by sector and size tercile")
    s.add_argument("--split", choices=["dev", "test"], required=True)
    s.add_argument("--allow-test", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    body = cmd_size(args) if args.command == "size" else cmd_slices(args)
    record = {
        "command": " ".join(
            ["uv run python -m filinglens.eval.fairness", *(shlex.quote(a) for a in argv)]
        ),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    name = "fairness_size.json" if args.command == "size" else f"fairness_{args.split}.json"
    out = Path("bench") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
