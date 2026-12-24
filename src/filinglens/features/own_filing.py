"""Annual figures and ratios as each year was first reported (FL-M10, version 1.1.1).

fct_financials.value is "as last reported": when a later filing restates a year, the later number
wins. A ratio of two such numbers can mix two bases. Merck's 2019 revenue was restated after a
spin-off (46,840 to 39,121 million) and 2018 was not, so 2019 looked like a fall of 7.5%, where the
company reported a rise of 11%.

Here, all numbers of a fiscal year come from one filing: the first 10-K that reports the year,
which is normally that year's own 10-K. It also gives the year before, on the same basis.
- Revenue is the first of REVENUE_TAGS that the filing has for the year; the year before uses the
  same tag. Net income and operating income come from the same filing.
- Balances come from the first 10-K that reports total assets for the date (a 10-K shows two
  balance sheets but three income statements, so this can be another filing for early years).
Later restatements are not applied; the filing's accession number is kept with every row.

build: writes data/features/annual_first_reported.parquet, which the site's export reads. The peer
recommender keeps data/features/annual_ratios.parquet: it uses each company's latest year only.

check: compares growth and margins in annual_ratios.parquet (what version 1.1.0 showed) with the
ones built here, for the fiscal years with risk text, and writes bench/restatement_check.json.

    uv run python -m filinglens.features.own_filing build
    uv run python -m filinglens.features.own_filing check
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from filinglens.features.bench_ratios import REVENUE_TAGS
from filinglens.features.ratios import MAX_GAP_DAYS, MIN_GAP_DAYS

DB = Path("data/filinglens.duckdb")
RATIOS = Path("data/features/annual_ratios.parquet")
FIRST_REPORTED = Path("data/features/annual_first_reported.parquet")
UNIVERSE = Path("dbt/seeds/universe.csv")
OUT = Path("bench/restatement_check.json")
YEARS = (2018, 2025)  # the fiscal years with risk text
TOLERANCE = 0.01  # one percentage point
SHOWN = ("revenue_growth", "net_margin", "operating_margin")


def first_reported_sql(facts: str) -> str:
    """One row per company and fiscal year end that has annual revenue (see the module's rule)."""
    tags = ", ".join(f"'{t}'" for t in REVENUE_TAGS)
    order = " ".join(f"when '{t}' then {i}" for i, t in enumerate(REVENUE_TAGS))
    earliest = "order by filed_date, accepted_at, accession_number"
    year_before = f"between {MIN_GAP_DAYS} and {MAX_GAP_DAYS}"
    return f"""
with facts as (
    select cik, accession_number, filed_date, accepted_at, tag, value_date, duration_quarters,
        cast(value as double) as value
    from {facts}
    where unit = 'USD' and form = '10-K'
        and ((duration_quarters = 4
                and tag in ({tags}, 'NetIncomeLoss', 'OperatingIncomeLoss'))
            or (duration_quarters = 0 and tag in ('Assets', 'Liabilities', 'StockholdersEquity')))
),
revenue as (  -- the first 10-K with revenue for the year, and its preferred tag
    select cik, value_date, accession_number, tag, value from facts
    where tag in ({tags})
    qualify row_number() over (
        partition by cik, value_date
        {earliest}, case tag {order} end, value desc
    ) = 1
),
income as (
    select r.cik, r.value_date,
        max(case when f.tag = 'NetIncomeLoss' then f.value end) as net_income,
        max(case when f.tag = 'OperatingIncomeLoss' then f.value end) as operating_income
    from revenue as r
    inner join facts as f
        on r.accession_number = f.accession_number and r.value_date = f.value_date
    where f.duration_quarters = 4
    group by r.cik, r.value_date
),
revenue_before as (  -- the same tag, one year earlier, in the same filing
    select r.cik, r.value_date, max(f.value) as prior_revenue
    from revenue as r
    inner join facts as f
        on r.accession_number = f.accession_number and r.tag = f.tag
        and r.value_date - f.value_date {year_before}
    group by r.cik, r.value_date
),
sheet as (  -- the first 10-K with total assets for the date
    select cik, value_date, accession_number, value as assets from facts
    where tag = 'Assets'
    qualify row_number() over (partition by cik, value_date {earliest}) = 1
),
balance as (
    select s.cik, s.value_date, s.assets,
        max(case when f.tag = 'Liabilities' and f.value_date = s.value_date
            then f.value end) as liabilities,
        max(case when f.tag = 'StockholdersEquity' and f.value_date = s.value_date
            then f.value end) as equity,
        max(case when f.tag = 'Assets' and s.value_date - f.value_date {year_before}
            then f.value end) as prior_assets
    from sheet as s
    inner join facts as f on s.accession_number = f.accession_number and s.cik = f.cik
    where f.duration_quarters = 0
    group by s.cik, s.value_date, s.assets
)
select r.cik, r.value_date, r.accession_number, r.tag as revenue_tag, r.value as revenue,
    v.prior_revenue, i.net_income, i.operating_income,
    b.assets, b.prior_assets, b.liabilities, b.equity
from revenue as r
inner join income as i on r.cik = i.cik and r.value_date = i.value_date
left join revenue_before as v on r.cik = v.cik and r.value_date = v.value_date
left join balance as b on r.cik = b.cik and r.value_date = b.value_date
order by r.cik, r.value_date
"""


def with_ratios(rows: pd.DataFrame) -> pd.DataFrame:
    """The six ratios of features.ratios, with the year before taken from the same filing. A ratio
    is empty where its denominator is missing or not above zero."""
    out = rows.copy()

    def over(numerator: str, denominator: str) -> pd.Series:
        return out[numerator] / out[denominator].where(out[denominator] > 0)

    out["net_margin"] = over("net_income", "revenue")
    out["operating_margin"] = over("operating_income", "revenue")
    out["liabilities_to_equity"] = over("liabilities", "equity")
    out["equity_multiplier"] = over("assets", "equity")
    out["revenue_growth"] = over("revenue", "prior_revenue") - 1.0
    out["assets_growth"] = over("assets", "prior_assets") - 1.0
    return out


def load_first_reported(con: Any, facts: str) -> pd.DataFrame:
    df = con.execute(first_reported_sql(facts)).df()
    df["cik"] = df["cik"].astype("int64")
    df["value_date"] = pd.to_datetime(df["value_date"])
    return with_ratios(df)


def compare(shown: pd.DataFrame, first: pd.DataFrame, tickers: dict[int, str]) -> dict:
    """Where the ratios of version 1.1.0 and the first-reported ones differ by over TOLERANCE."""
    both = shown.merge(first, on=["cik", "value_date"], how="left", suffixes=("", "_first"))
    year = both["value_date"].dt.year
    both = both[(year >= YEARS[0]) & (year <= YEARS[1])]
    out: dict[str, Any] = {
        "company_years_shown": len(both),
        "company_years_without_a_10k_value": int(both["revenue_first"].isna().sum()),
    }
    changed: set[tuple[int, int]] = set()
    for name in SHOWN:
        a, b = both[name], both[f"{name}_first"]
        comparable = a.notna() & b.notna()
        far = both[comparable & ((a - b).abs() > TOLERANCE)]
        gap = (far[name] - far[f"{name}_first"]).abs()
        rows = [
            {
                "ticker": tickers.get(int(r["cik"]), str(r["cik"])),
                "fiscal_year": int(r["value_date"].year),
                "shown": round(float(r[name]), 4),
                "first_reported": round(float(r[f"{name}_first"]), 4),
            }
            for _, r in far.loc[gap.sort_values(ascending=False, kind="stable").index].iterrows()
        ]
        changed |= {(int(r["cik"]), int(r["value_date"].year)) for _, r in far.iterrows()}
        opposite = comparable & (a * b < 0) & ((a - b).abs() > TOLERANCE)
        out[name] = {
            "compared": int(comparable.sum()),
            "shown_only_before": int((a.notna() & b.isna()).sum()),
            "new": int((a.isna() & b.notna()).sum()),
            "differ_over_1_point": len(rows),
            "opposite_sign": int(opposite.sum()),
            "rows": rows,
        }
    out["company_years_affected"] = len(changed)
    out["companies_affected"] = len({cik for cik, _ in changed})
    return out


@contextmanager
def inside(folder: Path) -> Iterator[None]:
    """dbt's views name the warehouse relative to dbt/, so they only work from there."""
    before = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def read_warehouse(db: Path = DB) -> pd.DataFrame:
    con = duckdb.connect(db.resolve().as_posix(), read_only=True)
    con.execute("LOAD iceberg")
    con.execute("SET memory_limit = '6GB'")
    con.execute("SET threads = 8")
    with inside(Path("dbt")):
        return load_first_reported(con, "main.int_fsds__company_facts")


def cmd_build() -> None:
    df = read_warehouse()
    FIRST_REPORTED.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FIRST_REPORTED, index=False)
    print(f"{FIRST_REPORTED}: {len(df)} rows, {df['cik'].nunique()} companies")


def cmd_check() -> None:
    universe = pd.read_csv(UNIVERSE)
    tickers = {int(c): t for c, t in zip(universe["cik"], universe["ticker"], strict=True)}
    report = {
        "command": "uv run python -m filinglens.features.own_filing check",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tolerance": TOLERANCE,
        "fiscal_years": list(YEARS),
        **compare(pd.read_parquet(RATIOS), pd.read_parquet(FIRST_REPORTED), tickers),
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    for key, value in report.items():
        if key not in SHOWN:
            print(f"{key}: {value}")
    for name in SHOWN:
        r = report[name]
        print(f"\n{name}: {r['differ_over_1_point']} of {r['compared']} differ by more than"
              f" 1 point, {r['opposite_sign']} have the opposite sign;"
              f" {r['shown_only_before']} only in 1.1.0, {r['new']} new")  # fmt: skip
        for x in r["rows"][:12]:
            print(f"  {x['ticker']:<6} {x['fiscal_year']}  1.1.0 {x['shown']:>9.1%}"
                  f"  first reported {x['first_reported']:>9.1%}")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Annual figures as each year was first reported")
    parser.add_argument("command", choices=["build", "check"])
    args = parser.parse_args(argv)
    if args.command == "build":
        cmd_build()
    else:
        cmd_check()


if __name__ == "__main__":
    main()
