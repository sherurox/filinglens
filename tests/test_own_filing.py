"""Figures as first reported: a later restatement must not change that year's ratios."""

import duckdb
import pandas as pd
import pytest

from filinglens.features.own_filing import compare, load_first_reported

REV, OTHER = "Revenues", "SalesRevenueNet"
FACTS = [
    # cik, filing, form, filed, tag, value_date, quarters, value (Merck's real numbers, in millions)
    (1, "k18", "10-K", "2019-02-27", REV, "2018-12-31", 4, 42294.0),
    (1, "k18", "10-K", "2019-02-27", REV, "2017-12-31", 4, 40122.0),
    (1, "k19", "10-K", "2020-02-26", REV, "2019-12-31", 4, 46840.0),
    (1, "k19", "10-K", "2020-02-26", REV, "2018-12-31", 4, 42294.0),
    (1, "k19", "10-K", "2020-02-26", "NetIncomeLoss", "2019-12-31", 4, 9843.0),
    (1, "k19", "10-K", "2020-02-26", REV, "2019-12-31", 1, 11868.0),  # a quarter: left out
    (1, "k19a", "10-K/A", "2020-05-01", REV, "2019-12-31", 4, 1.0),  # an amendment: left out
    (1, "k21", "10-K", "2022-02-25", REV, "2021-12-31", 4, 48704.0),
    (1, "k21", "10-K", "2022-02-25", REV, "2020-12-31", 4, 41518.0),
    (1, "k21", "10-K", "2022-02-25", REV, "2019-12-31", 4, 39121.0),  # 2019 restated
    (1, "k19", "10-K", "2020-02-26", "Assets", "2019-12-31", 0, 84397.0),
    (1, "k19", "10-K", "2020-02-26", "Assets", "2018-12-31", 0, 82637.0),
    (1, "k19", "10-K", "2020-02-26", "StockholdersEquity", "2019-12-31", 0, 25907.0),
    (1, "k21", "10-K", "2022-02-25", "Assets", "2019-12-31", 0, 5.0),  # a later sheet: left out
    # company 2 changes its tag: both years must come from the same one
    (2, "b20", "10-K", "2021-02-01", REV, "2020-12-31", 4, 110.0),
    (2, "b20", "10-K", "2021-02-01", OTHER, "2020-12-31", 4, 90.0),
    (2, "b20", "10-K", "2021-02-01", OTHER, "2019-12-31", 4, 80.0),
    (2, "b20", "10-K", "2021-02-01", REV, "2019-12-31", 4, 100.0),
]


@pytest.fixture
def own() -> pd.DataFrame:
    con = duckdb.connect()
    con.execute(
        "create table f (cik bigint, accession_number varchar, form varchar, filed_date date,"
        " tag varchar, value_date date, duration_quarters int, value decimal(28, 4),"
        " unit varchar default 'USD', accepted_at timestamp default '2020-01-01')"
    )
    con.executemany(
        "insert into f (cik, accession_number, form, filed_date, tag, value_date,"
        " duration_quarters, value) values (?, ?, ?, ?, ?, ?, ?, ?)",
        FACTS,
    )
    return load_first_reported(con, "f")


def row(df: pd.DataFrame, cik: int, year: int) -> pd.Series:
    return df[(df["cik"] == cik) & (df["value_date"].dt.year == year)].iloc[0]


def test_a_later_restatement_does_not_touch_the_year_itself(own):
    r = row(own, 1, 2019)
    assert r["accession_number"] == "k19" and r["revenue"] == 46840.0
    assert r["revenue_growth"] == pytest.approx(0.10748, abs=1e-5)
    assert r["net_margin"] == pytest.approx(9843 / 46840)


def test_growth_uses_the_year_before_as_the_same_filing_gives_it(own):
    assert row(own, 1, 2021)["revenue_growth"] == pytest.approx(48704 / 41518 - 1)


def test_a_year_without_its_own_10k_comes_from_the_first_later_one(own):
    # company 1's 10-K for 2020 is not in the data: the 2021 filing is the first with that year
    r = row(own, 1, 2020)
    assert r["accession_number"] == "k21" and r["revenue"] == 41518.0
    # 2019 is there on the same (restated) basis, so the growth is like for like
    assert r["revenue_growth"] == pytest.approx(41518 / 39121 - 1)
    # 2017 is the oldest year in the first filing: there is nothing to compare it with
    assert pd.isna(row(own, 1, 2017)["revenue_growth"])


def test_balances_come_from_one_sheet(own):
    r = row(own, 1, 2019)
    assert r["assets"] == 84397.0
    assert r["assets_growth"] == pytest.approx(84397 / 82637 - 1)
    assert r["equity_multiplier"] == pytest.approx(84397 / 25907)
    assert pd.isna(r["liabilities_to_equity"])


def test_both_years_come_from_the_same_tag(own):
    assert row(own, 2, 2020)["revenue_growth"] == pytest.approx(0.10)


def test_compare_counts_what_the_site_shows_differently(own):
    shown = pd.DataFrame(
        {
            "cik": [1, 1, 2],
            "value_date": pd.to_datetime(["2018-12-31", "2019-12-31", "2020-12-31"]),
            "revenue": [42294.0, 39121.0, 110.0],
            "net_income": [None, 9843.0, None],
            "operating_income": [None, None, None],
            "revenue_growth": [0.0541, -0.0750, 0.105],
            "net_margin": [None, 9843 / 39121, None],
            "operating_margin": [None, None, None],
        }
    ).astype({"net_margin": "float64", "operating_margin": "float64"})
    out = compare(shown, own, {1: "MRK", 2: "BBB"})
    assert out["revenue_growth"]["differ_over_1_point"] == 1
    assert out["revenue_growth"]["opposite_sign"] == 1
    assert out["revenue_growth"]["rows"][0] == {
        "ticker": "MRK",
        "fiscal_year": 2019,
        "shown": -0.075,
        "first_reported": 0.1075,
    }
    assert out["net_margin"]["differ_over_1_point"] == 1
    assert (out["company_years_affected"], out["companies_affected"]) == (1, 1)
