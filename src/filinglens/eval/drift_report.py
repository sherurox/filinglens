"""Drift report: which risk categories and features changed between FY2019 and FY2025 (FL-M7 T6).

Input: data/interim/eval/drift_rows.parquet (T5): 256 panel companies x 2 years x 4 paragraphs,
with text features and the served student's category and confidence. The rule
(bench/m7_drift_rule.json) is committed before this report is run.

Category drift (the decision). The paragraphs are paired by company (4 per company in each year),
so they are not 2,048 independent draws: one company's style moves all its paragraphs together.
For each category, company c contributes d_c = (its 2025 paragraphs in the category) - (its 2019
paragraphs in the category). Under "no drift" each company's two years are exchangeable, so the
sign of d_c is a coin flip: the sign-flip permutation test compares the observed mean of d with
the means after random sign flips (10,000 flips, seeded). p-values are Holm-adjusted over the
categories tested; a category drifted when its adjusted p < 0.05. The share change is
mean(d) / 4 with a 95% bootstrap interval that resamples companies (2,000 resamples, seeded).

Confidence: per category, the mean chosen-category confidence of the paragraphs assigned to it in
each year, and the change with a company-bootstrap interval (descriptive only; a confidence shift
inside a category is not a test of the decision rule).

The Evidently report (overall confidence and the text features, HTML) is eval/drift_html.py, run in
its own venv: Evidently 0.7.23 doesn't import with the project's pandas 3 (decision 29 Nov).

    uv run python -m filinglens.eval.drift_report
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROWS = Path("data/interim/eval/drift_rows.parquet")
RULE = Path("bench/m7_drift_rule.json")
SUMMARY = Path("bench/drift_summary.json")
YEARS = (2019, 2025)
PER_COMPANY_YEAR = 4
N_PERM, N_BOOT, SEED = 10_000, 2000, 0
ALPHA = 0.05
MIN_CONF_ROWS = 20  # per year, for a category's confidence line
NOT_CATEGORIES = ("invalid", "missing")


def company_differences(rows: Sequence[dict], category: str) -> np.ndarray:
    """d_c per company: 2025 count minus 2019 count of paragraphs in `category`, in CIK order."""
    counts: dict[int, list[int]] = {}
    for r in rows:
        pair = counts.setdefault(int(r["cik"]), [0, 0])
        if r["category"] == category:
            pair[YEARS.index(int(r["period_year"]))] += 1
    return np.array([counts[c][1] - counts[c][0] for c in sorted(counts)], dtype=float)


def sign_flip_p(d: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """Two-sided p-value of mean(d) = 0 by random sign flips; (1 + hits) / (1 + n_perm), so it is
    never 0. A d that is all zeros gives 1.0."""
    if not np.any(d):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    signs = rng.choice((-1.0, 1.0), size=(n_perm, d.size))
    flipped = np.abs((signs * d).mean(axis=1))
    hits = int(np.sum(flipped >= observed - 1e-12))
    return (1 + hits) / (1 + n_perm)


def holm(p: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1), in the input order."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_mean_ci(d: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of mean(d), resampling the companies (entries of d)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def category_drift(rows: Sequence[dict]) -> list[dict]:
    """One line per category seen in either year (not "invalid" / "missing"), with counts,
    shares, the share change and its interval, the sign-flip p-value, Holm, and the verdict."""
    categories = sorted({r["category"] for r in rows} - set(NOT_CATEGORIES))
    per_year = {y: sum(int(r["period_year"]) == y for r in rows) for y in YEARS}
    lines = []
    for k in categories:
        d = company_differences(rows, k)
        n = {y: sum(int(r["period_year"]) == y and r["category"] == k for r in rows) for y in YEARS}
        low, high = bootstrap_mean_ci(d)
        lines.append(
            {
                "category": k,
                "count_2019": n[YEARS[0]],
                "count_2025": n[YEARS[1]],
                "share_2019": round(n[YEARS[0]] / per_year[YEARS[0]], 4),
                "share_2025": round(n[YEARS[1]] / per_year[YEARS[1]], 4),
                "share_change": round(float(d.mean()) / PER_COMPANY_YEAR, 4),
                "share_change_ci95": [
                    round(low / PER_COMPANY_YEAR, 4),
                    round(high / PER_COMPANY_YEAR, 4),
                ],  # fmt: skip
                "companies_changed": int(np.count_nonzero(d)),
                "p": round(sign_flip_p(d), 5),
            }
        )
    for line, adjusted in zip(lines, holm([x["p"] for x in lines]), strict=True):
        line["p_holm"] = round(adjusted, 5)
        line["drifted"] = adjusted < ALPHA
        line["direction"] = (
            ("up" if line["share_change"] > 0 else "down") if line["drifted"] else None
        )
    return lines


def year_means(rows: Sequence[dict], category: str) -> tuple[float | None, float | None]:
    """Mean chosen-category confidence of `category`'s rows in 2019 and in 2025 (None if none)."""
    out = []
    for y in YEARS:
        vals = [r["chosen_confidence"] for r in rows
                if int(r["period_year"]) == y and r["category"] == category]  # fmt: skip
        out.append(float(np.mean(vals)) if vals else None)
    return out[0], out[1]


def confidence_by_category(rows: Sequence[dict], n_boot: int = N_BOOT, seed: int = SEED) -> list:
    """Mean chosen-category confidence per category and year (valid rows with a confidence), and
    the change with a 95% interval from resampling companies. Categories with fewer than
    MIN_CONF_ROWS rows in a year are listed with their counts only.

    Each company's per-year sum and count of confidences are tabulated once, so a resample is a
    weighted mean of those (the same number as recomputing from the resampled rows)."""
    usable = [r for r in rows if r["valid"] and r["chosen_confidence"] is not None]
    ciks = sorted({int(r["cik"]) for r in usable})
    pos = {c: i for i, c in enumerate(ciks)}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(ciks), size=(n_boot, len(ciks))) if ciks else None
    out = []
    for k in sorted({r["category"] for r in usable}):
        total = np.zeros((len(ciks), 2))
        count = np.zeros((len(ciks), 2))
        for r in usable:
            if r["category"] == k:
                j = YEARS.index(int(r["period_year"]))
                total[pos[int(r["cik"])], j] += r["chosen_confidence"]
                count[pos[int(r["cik"])], j] += 1
        n = count.sum(axis=0).astype(int)
        line = {"category": k, "rows_2019": int(n[0]), "rows_2025": int(n[1])}
        if min(n) >= MIN_CONF_ROWS:
            m19, m25 = year_means(usable, k)
            assert m19 is not None and m25 is not None  # both years have rows
            t, c = total[picks].sum(axis=1), count[picks].sum(axis=1)  # (n_boot, 2)
            ok = (c > 0).all(axis=1)
            diffs = t[ok, 1] / c[ok, 1] - t[ok, 0] / c[ok, 0]
            low, high = np.percentile(diffs, [2.5, 97.5])
            line |= {"mean_2019": round(m19, 4), "mean_2025": round(m25, 4),
                     "change": round(m25 - m19, 4),
                     "change_ci95": [round(float(low), 4), round(float(high), 4)]}  # fmt: skip
        out.append(line)
    return out


def year_profile(frame) -> dict:
    """Descriptive per-year numbers for the write-up (direction of each column's change): mean
    and median words, mean digit-word share, mean chosen-category confidence, invalid answers,
    and the share of paragraphs that mention each theme. Not a test."""
    out = {}
    for y in YEARS:
        part = frame[frame["period_year"] == y]
        conf = part["chosen_confidence"].dropna()
        themes = sorted(c for c in part.columns if c.startswith("theme_"))
        out[str(y)] = {
            "rows": int(len(part)),
            "n_words_mean": round(float(part["n_words"].mean()), 2),
            "n_words_median": float(part["n_words"].median()),
            "digit_word_share_mean": round(float(part["digit_word_share"].mean()), 4),
            "chosen_confidence_mean": round(float(conf.mean()), 4),
            "chosen_confidence_median": round(float(conf.median()), 4),
            "invalid": int((part["category"] == "invalid").sum()),
            "theme_share": {
                t.removeprefix("theme_"): round(float(part[t].mean()), 4) for t in themes
            },  # fmt: skip
        }
    return out


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    argv = sys.argv[1:] if argv is None else argv
    if not RULE.is_file():
        raise SystemExit(f"{RULE} must be written and committed before the drift report")
    frame = pd.read_parquet(ROWS)
    rows = frame.to_dict("records")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    lines = category_drift(rows)
    record = {
        "command": " ".join(
            ["uv run python -m filinglens.eval.drift_report", *map(shlex.quote, argv)]
        ),
        "started_utc": started,
        "rows": len(rows),
        "per_year": {str(y): int((frame["period_year"] == y).sum()) for y in YEARS},
        "companies": int(frame["cik"].nunique()),
        "test": f"per-category sign-flip permutation over companies ({N_PERM} flips, seed {SEED}),"
        f" Holm over {len(lines)} categories, alpha {ALPHA}; share change CI: company bootstrap"
        f" ({N_BOOT}, seed {SEED})",
        "categories": lines,
        "drifted": [x["category"] for x in lines if x["drifted"]],
        "confidence_by_category": confidence_by_category(rows),
        "year_profile": year_profile(frame),
        "evidently": "bench/drift_evidently.json and bench/drift_report.html (eval/drift_html.py)",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    SUMMARY.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
