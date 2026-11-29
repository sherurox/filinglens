"""Fairness slices: public-float size classes and the slice table (FL-M7 T3)."""

import asyncio
import json

import pytest

from filinglens.eval import fairness
from filinglens.eval.fairness import (
    company_size,
    confirm,
    confusions,
    fetch_concepts,
    float_values,
    joined_rows,
    present_macro_f1,
    slice_table,
    tercile,
    tercile_cuts,
)
from filinglens.eval.slices import slice_gap

LABELS = ["cyber", "macro", "people", "regulatory"]


def entry(accn, fy, val, form="10-K"):
    return {"accn": accn, "fy": fy, "form": form, "val": val, "end": f"{fy}-06-30"}


def test_float_values_keeps_original_10ks_in_corpus_years_once_each():
    concept = {
        "units": {
            "USD": [
                entry("a1", 2019, 100),
                entry("a1", 2019, 100),  # the same filing listed twice
                entry("a2", 2020, 300, form="10-K/A"),  # amendment repeats the cover
                entry("a3", 2017, 50),  # before the corpus years
                entry("a4", 2021, 200),
                entry("a5", 2022, 900, form="10-Q"),
            ],
            "shares": [entry("s1", 2021, 7)],
        }
    }
    assert [v["accn"] for v in float_values(concept)] == ["a1", "a4"]
    assert float_values(None) == [] and float_values({}) == []
    assert company_size(float_values(concept)) == 150.0  # median of 100 and 200
    assert company_size([]) is None
    assert company_size([{"val": 0.0}]) == 0.0  # a reported zero is a value


def test_tercile_cuts_and_classes():
    cuts = tercile_cuts([1.0, 2.0, 3.0, None, 4.0, 5.0, 6.0])
    assert cuts == pytest.approx((2.6667, 4.3333), abs=1e-4)
    low, high = cuts
    assert [tercile(x, cuts) for x in (1.0, low, 3.0, high, 6.0, None)] == [
        "small",
        "small",
        "mid",
        "mid",
        "large",
        "missing",
    ]  # fmt: skip  (each cut belongs to the class below it)
    with pytest.raises(ValueError):
        tercile_cuts([1.0, None, 2.0])


class Response:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class NotFound(Exception):
    def __init__(self, status):
        self.response = type("R", (), {"status_code": status})()


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes, self.urls = outcomes, []

    async def get(self, url):
        self.urls.append(url)
        out = self.outcomes[int(url.split("CIK")[1][:10])]
        if isinstance(out, Exception):
            raise out
        return Response(out)


def test_fetch_caches_bodies_and_404s_and_reraises_other_errors(tmp_path):
    client = FakeClient({1: {"units": {}}, 2: NotFound(404), 3: NotFound(503)})
    with pytest.raises(NotFound):
        asyncio.run(fetch_concepts(client, [1, 2, 3], tmp_path))
    assert json.loads((tmp_path / "CIK0000000002.json").read_text()) == {"missing": True}
    assert fairness.read_concept(2, tmp_path) is None
    assert client.urls[0].endswith("/CIK0000000001/dei/EntityPublicFloat.json")

    again = FakeClient({1: {"units": {}}, 2: NotFound(404), 4: {"units": {}}})
    counts = asyncio.run(fetch_concepts(again, [1, 2, 4], tmp_path))
    assert counts == {"cached": 2, "fetched": 1, "not_reported": 0}  # a rerun asks only CIK 4
    assert len(again.urls) == 1


def test_present_macro_f1_ignores_categories_absent_from_the_rows():
    assert present_macro_f1(["cyber", "cyber"], ["cyber", "cyber"], LABELS) == 1.0
    # "invalid" is never a label, but counts as a wrong answer for cyber
    assert present_macro_f1(["cyber", "cyber"], ["cyber", "invalid"], LABELS) == pytest.approx(
        2 / 3
    )


def rows_for_table():
    gold = [{"para_id": f"p{i}", "cik": i % 4, "sector": "finance" if i < 6 else "retail",
             "category": LABELS[i % 2]} for i in range(12)]  # fmt: skip
    preds = {f"p{i}": {"category": LABELS[i % 2], "valid": True} for i in range(6)}
    preds |= {f"p{i}": {"category": "people", "valid": i != 11} for i in range(6, 12)}
    return joined_rows(gold, preds, {0: "small", 1: "small", 2: "large"})


def test_joined_rows_mark_invalid_and_missing_size():
    rows = rows_for_table()
    assert rows[11]["pred"] == "invalid" and rows[6]["pred"] == "people"
    assert {r["size"] for r in rows if r["cik"] == 3} == {"missing"}


def test_slice_table_matches_slice_gap_and_present_f1():
    rows = rows_for_table()
    table = slice_table(rows, "sector", LABELS, n_boot=200)
    finance, retail = table
    assert (finance["value"], finance["rows"], finance["accuracy"]) == ("finance", 6, 1.0)
    assert (retail["accuracy"], retail["macro_f1"]) == (0.0, 0.0)
    assert finance["categories_present"] == 2 and retail["categories_present"] == 3
    # the gap is slice minus rest, the same number slices.py computes
    gold, pred = [r["gold"] for r in rows], [r["pred"] for r in rows]
    inside = [r["sector"] == "finance" for r in rows]
    assert (finance["gap_vs_rest"], *finance["gap_ci95"]) == slice_gap(
        gold, pred, inside, LABELS, 200, fairness.SEED
    )
    assert finance["gap_vs_rest"] == pytest.approx(
        finance["macro_f1"] - retail["macro_f1"], abs=1e-4
    )


def test_a_single_slice_has_no_gap():
    rows = [r for r in rows_for_table() if r["sector"] == "finance"]
    (only,) = slice_table(rows, "sector", LABELS, n_boot=200)
    assert "gap_vs_rest" not in only


def test_confusions_list_wrong_answers_most_frequent_first():
    gold = ["cyber", "cyber", "macro", "macro", "people"]
    pred = ["macro", "macro", "macro", "invalid", "cyber"]
    assert confusions(gold, pred) == [
        ["cyber", "macro", 2], ["macro", "invalid", 1], ["people", "cyber", 1],
    ]  # fmt: skip
    assert confusions(["cyber"], ["cyber"]) == []


def test_flag_needs_enough_rows_and_an_interval_without_0():
    rows = rows_for_table()
    finance, retail = slice_table(rows, "sector", LABELS, n_boot=200)
    # finance is all right and retail all wrong: the interval excludes 0 ...
    assert finance["ci_includes_0"] is False and finance["rows"] == 6
    # ... but 6 rows is below the minimum, so neither is flagged
    assert finance["flagged"] is False and retail["flagged"] is False
    bigger = rows + [r | {"para_id": r["para_id"] + "b"} for r in rows]  # 12 rows per sector
    finance2, _ = slice_table(bigger, "sector", LABELS, n_boot=200)
    assert finance2["rows"] == 12 and finance2["flagged"] is True


def line(value, gap, flagged):
    return {"slice": "sector", "value": value, "gap_vs_rest": gap, "flagged": flagged}


def test_confirm_needs_both_splits_flagged_with_the_same_sign():
    dev = [line("retail", -0.33, True), line("finance", 0.33, True), line("mining", 0.1, False)]
    test = [
        line("retail", -0.2, True),  # confirmed
        line("finance", -0.25, True),  # flagged, but the sign flipped
        line("mining", 0.3, True),  # flagged on test only
        line("services", -0.4, True),  # no dev line at all
        line("transport", -0.1, False),  # not flagged on test
    ]
    out = {x["value"]: x for x in confirm(test, dev)}
    assert out["retail"]["confirmed"] and out["retail"]["dev_gap"] == -0.33
    assert not out["finance"]["confirmed"]
    assert not out["mining"]["confirmed"] and out["mining"]["dev_flagged"] is False
    assert not out["services"]["confirmed"] and out["services"]["dev_gap"] is None
    assert not out["transport"]["confirmed"]
