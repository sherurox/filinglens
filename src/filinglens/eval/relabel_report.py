"""Agreement report for the human re-label (FL-M8 T11; rule bench/m8_relabel_rule.json, "metrics").

    uv run python -m filinglens.eval.relabel_report      # writes bench/relabel_agreement.json

Written and committed before pass 2 existed, and tested on made-up rows only, so the analysis
was fixed before any result was seen. It compares, over the 33 sampled paragraphs:

- intra-rater: pass 1 vs pass 2 (the same volunteer, at least 7 days apart);
- hand vs silver (primary): pass 1 vs the silver label (ibm-granite/granite-4.1-3b), plus the
  pass-1 x silver category confusion table;
- secondary: pass 2 vs silver, and pass 1 vs the check labeler (Qwen/Qwen3-4B-AWQ) on the rows
  where the check labeler answered validly.

Each comparison reports observed agreement and Cohen's kappa for category (12 labels,
unweighted), and for severity on the rows where both sides gave one (1 < 2 < 3; unweighted and
quadratic). Kappa comes from filinglens.eval.agreement (hand-written in T6). The label sets are
fixed (all 12 categories; severities 1, 2, 3), not taken from the data, so a resample that
happens to lack severity 2 still weights a 1-vs-3 miss as the largest one.

Intervals: 95% percentile bootstrap over paragraphs, 2,000 resamples, seed 20261205. Every
statistic of one comparison uses the same resamples. A resample where kappa is undefined
(expected agreement 1) is skipped and counted, as the rule says.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Hashable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.eval.agreement import cohen_kappa, observed_agreement
from filinglens.extract.gold_set import GOLD, SPLITS, load_split
from filinglens.extract.hand_label import (
    CATEGORIES,
    GUIDE_VERSION,
    HUMAN,
    MIN_GAP,
    SEVERITIES,
    pass_path,
    read_jsonl,
)

N_BOOT = 2000
SEED = 20261205
OUT = Path("bench/relabel_agreement.json")
UNDEFINED = "expected agreement is 1: both sides used one and the same label on every row"

Stat = Callable[[Sequence[Hashable], Sequence[Hashable]], float | None]


class ReportError(Exception):
    """The inputs break the rule (missing rows, unknown labels, passes too close together)."""


def load_pass(path: Path, sample_ids: list[str]) -> dict[str, dict]:
    """para_id -> label row; exactly one valid row per sampled paragraph, or ReportError."""
    rows = read_jsonl(path)
    by_id: dict[str, dict] = {}
    for r in rows:
        pid = r["para_id"]
        if pid in by_id:
            raise ReportError(f"{path.name}: two rows for {pid}")
        if r["category"] not in CATEGORIES:
            raise ReportError(f"{path.name}: unknown category {r['category']!r} for {pid}")
        want_none = r["category"] == "not_a_risk"
        if (r["severity"] is None) != want_none or (
            r["severity"] is not None and r["severity"] not in SEVERITIES
        ):
            raise ReportError(f"{path.name}: severity {r['severity']!r} invalid for {pid}")
        by_id[pid] = r
    if set(by_id) != set(sample_ids):
        missing = len(set(sample_ids) - set(by_id))
        extra = len(set(by_id) - set(sample_ids))
        raise ReportError(f"{path.name}: {missing} sampled rows missing, {extra} not sampled")
    return by_id


def load_silver(sample: list[dict], gold: Path = GOLD) -> dict[str, dict]:
    """para_id -> silver and check-labeler fields, for the sampled rows (text hash checked)."""
    wanted = {r["para_id"]: r["text_sha256"] for r in sample}
    out = {}
    for split in SPLITS:
        for row in load_split(split, gold, allow_test=True):  # rule: test rows are in scope
            pid = row["para_id"]
            if pid in wanted:
                if row["text_sha256"] != wanted[pid]:
                    raise ReportError(f"text changed since the sample was drawn: {pid}")
                keys = ("category", "severity", "check_category", "check_severity", "check_model")
                out[pid] = {k: row.get(k) for k in keys}
    if len(out) != len(wanted):
        raise ReportError(f"{len(wanted) - len(out)} sampled rows not in the silver set")
    return out


def check_gap(pass1: dict[str, dict], pass2: dict[str, dict]) -> dict:
    """The rule's 7-day gap, from the label timestamps; ReportError if it was not kept."""
    last1 = max(datetime.fromisoformat(r["labeled_utc"]) for r in pass1.values())
    first2 = min(datetime.fromisoformat(r["labeled_utc"]) for r in pass2.values())
    if first2 - last1 < MIN_GAP:
        raise ReportError(f"pass 2 started {first2 - last1} after pass 1 ended (rule: 7 days)")
    return {
        "pass1_last_utc": last1.isoformat(),
        "pass2_first_utc": first2.isoformat(),
        "gap_hours": round((first2 - last1).total_seconds() / 3600, 2),
    }


def bootstrap(a: list, b: list, stat: Stat, n: int = N_BOOT, seed: int = SEED) -> dict:
    """The statistic on the full rows, and its 95% percentile interval over resampled rows."""
    import numpy as np

    value = stat(a, b)
    rng = np.random.default_rng(seed)  # same seed -> same resamples for every statistic
    m = len(a)
    values, skipped = [], 0
    for _ in range(n):
        idx = rng.integers(0, m, m)
        v = stat([a[i] for i in idx], [b[i] for i in idx])
        if v is None:
            skipped += 1
        else:
            values.append(v)
    out: dict = {"value": None if value is None else round(value, 4)}
    if value is None:
        out["reason"] = UNDEFINED
    if values:
        low, high = np.percentile(values, [2.5, 97.5])
        out["ci95"] = [round(float(low), 4), round(float(high), 4)]
    else:
        out["ci95"] = None
    out["resamples_used"] = len(values)
    out["resamples_skipped_undefined"] = skipped
    return out


def compare(a: list[dict], b: list[dict], n: int = N_BOOT, seed: int = SEED) -> dict:
    """Category and severity agreement between two aligned lists of {category, severity}."""
    cat_a, cat_b = [r["category"] for r in a], [r["category"] for r in b]

    def kappa_cat(x, y):
        return cohen_kappa(x, y, labels=CATEGORIES)

    both = [
        (x["severity"], y["severity"])
        for x, y in zip(a, b, strict=True)
        if x["severity"] is not None and y["severity"] is not None
    ]
    result: dict[str, Any] = {
        "rows": len(a),
        "category": {
            "observed_agreement": bootstrap(cat_a, cat_b, observed_agreement, n, seed),
            "kappa": bootstrap(cat_a, cat_b, kappa_cat, n, seed),
        },
        "severity": {"rows_with_both": len(both)},
    }
    if both:
        sev_a, sev_b = [p[0] for p in both], [p[1] for p in both]

        def kappa_sev(x, y):
            return cohen_kappa(x, y, labels=SEVERITIES)

        def kappa_sev_q(x, y):
            return cohen_kappa(x, y, labels=SEVERITIES, weights="quadratic")

        result["severity"] |= {
            "observed_agreement": bootstrap(sev_a, sev_b, observed_agreement, n, seed),
            "kappa": bootstrap(sev_a, sev_b, kappa_sev, n, seed),
            "kappa_quadratic": bootstrap(sev_a, sev_b, kappa_sev_q, n, seed),
        }
    return result


def confusion(a: list[str], b: list[str]) -> dict[str, dict[str, int]]:
    """Rows: the first side's category; columns: the second's; only non-zero cells."""
    table: dict[str, dict[str, int]] = {}
    for x, y in zip(a, b, strict=True):
        table.setdefault(x, {})
        table[x][y] = table[x].get(y, 0) + 1
    order = {c: i for i, c in enumerate(CATEGORIES)}
    return {
        x: dict(sorted(cols.items(), key=lambda kv: order[kv[0]]))
        for x, cols in sorted(table.items(), key=lambda kv: order[kv[0]])
    }


def check_valid(s: dict) -> bool:
    """The check labeler answered validly: a known category, and a severity that fits it."""
    if s.get("check_category") not in CATEGORIES:
        return False
    if s["check_category"] == "not_a_risk":
        return s.get("check_severity") is None
    return s.get("check_severity") in SEVERITIES


def pass_summary(rows: dict[str, dict]) -> dict:
    secs = [r["seconds"] for r in rows.values() if r.get("seconds") is not None]
    return {
        "rows": len(rows),
        "unsure": sum(bool(r.get("unsure")) for r in rows.values()),
        "guide_versions": sorted({r.get("guide_version") for r in rows.values()}, key=str),
        "median_seconds": round(statistics.median(secs), 1) if secs else None,
    }


def build_report(
    sample: list[dict], pass1: dict, pass2: dict, silver: dict, n: int = N_BOOT, seed: int = SEED
) -> dict:
    ids = [r["para_id"] for r in sample]  # the sample file's order
    p1, p2 = [pass1[i] for i in ids], [pass2[i] for i in ids]
    sv = [{"category": silver[i]["category"], "severity": silver[i]["severity"]} for i in ids]
    valid = [i for i in ids if check_valid(silver[i])]
    chk = [
        {"category": silver[i]["check_category"], "severity": silver[i]["check_severity"]}
        for i in valid
    ]
    return {
        "sample_rows": len(ids),
        "passes": {
            "pass1": pass_summary(pass1),
            "pass2": pass_summary(pass2),
            **check_gap(pass1, pass2),
        },
        "bootstrap": {
            "resamples": n,
            "seed": seed,
            "method": "95% percentile bootstrap over paragraphs; the same resamples for every "
            "statistic of one comparison; resamples with undefined kappa skipped and counted",
        },
        "intra_rater_pass1_vs_pass2": compare(p1, p2, n, seed),
        "hand_vs_silver": {
            "silver": "ibm-granite/granite-4.1-3b (FL-M2 silver labels)",
            "primary_pass1_vs_silver": compare(p1, sv, n, seed),
            "confusion_pass1_rows_x_silver_columns": confusion(
                [r["category"] for r in p1], [r["category"] for r in sv]
            ),
            "secondary_pass2_vs_silver": compare(p2, sv, n, seed),
            "secondary_pass1_vs_check_labeler": {
                "check_model": sorted({str(silver[i]["check_model"]) for i in ids}),
                "rows_valid": len(valid),
                **(compare([pass1[i] for i in valid], chk, n, seed) if valid else {}),
            },
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--human", type=Path, default=HUMAN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n", type=int, default=N_BOOT)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    try:
        sample = json.loads((args.human / "relabel_sample.json").read_text())["rows"]
        ids = [r["para_id"] for r in sample]
        pass1 = load_pass(pass_path(args.human, 1), ids)
        pass2 = load_pass(pass_path(args.human, 2), ids)
        silver = load_silver(sample, args.gold)
        report = build_report(sample, pass1, pass2, silver, n=args.n)
    except (ReportError, FileNotFoundError) as e:
        sys.exit(f"stopped: {e}")
    report = {
        "rule": "bench/m8_relabel_rule.json",
        "command": "python -m filinglens.eval.relabel_report " + " ".join(argv),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "guide_version": GUIDE_VERSION,
        **report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
