"""Drift statistics (company differences, sign-flip test, Holm, bootstraps) and the Evidently
helpers (FL-M7 T6)."""

import numpy as np
import pytest

from filinglens.eval.drift_html import column_results, columns, drifted_share
from filinglens.eval.drift_report import (
    bootstrap_mean_ci,
    category_drift,
    company_differences,
    confidence_by_category,
    holm,
    sign_flip_p,
    year_profile,
)


def rows_for(companies, cats_2019, cats_2025, conf=0.9):
    """Each company gets the same 4 categories per year, from the two lists."""
    out = []
    for cik in range(companies):
        for year, cats in ((2019, cats_2019), (2025, cats_2025)):
            for i, k in enumerate(cats):
                out.append({"cik": cik, "period_year": year, "category": k, "valid": True,
                            "chosen_confidence": conf, "para": f"{cik}-{year}-{i}"})  # fmt: skip
    return out


def test_company_differences_count_per_company():
    rows = rows_for(3, ["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert company_differences(rows, "a").tolist() == [-1.0, -1.0, -1.0]
    assert company_differences(rows, "b").tolist() == [1.0, 1.0, 1.0]
    assert company_differences(rows, "c").tolist() == [0.0, 0.0, 0.0]


def test_sign_flip_p():
    assert sign_flip_p(np.zeros(10)) == 1.0
    strong = np.ones(40)  # every company moved the same way
    assert sign_flip_p(strong, n_perm=2000) < 0.001
    mixed = np.array([1.0, -1.0] * 20)  # moves cancel out
    assert sign_flip_p(mixed, n_perm=2000) > 0.5
    assert sign_flip_p(strong, 2000, seed=1) == sign_flip_p(strong, 2000, seed=1)
    assert sign_flip_p(-strong, 2000) == sign_flip_p(strong, 2000)  # two-sided


def test_holm_matches_the_textbook_example():
    # p = [0.01, 0.04, 0.03, 0.005] -> sorted 0.005*4, 0.01*3, 0.03*2, 0.04*1 = .02 .03 .06 .06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == [1.0, 1.0]  # capped at 1 and monotone
    assert holm([]) == []


def test_bootstrap_mean_ci_brackets_the_mean():
    d = np.array([0.0, 1.0, 2.0, 1.0, 0.0, 1.0] * 10)
    low, high = bootstrap_mean_ci(d, n_boot=500)
    assert low < d.mean() < high
    assert bootstrap_mean_ci(np.ones(5), n_boot=100) == (1.0, 1.0)


def test_category_drift_flags_a_consistent_shift_only():
    rows = rows_for(40, ["a", "a", "b", "c"], ["a", "b", "b", "c"])
    # one row is invalid: never a category of its own
    rows[0] = rows[0] | {"category": "invalid"}
    lines = {x["category"]: x for x in category_drift(rows)}
    assert set(lines) == {"a", "b", "c"}
    a, b, c = lines["a"], lines["b"], lines["c"]
    assert (a["drifted"], a["direction"]) == (True, "down") and a["share_change"] == pytest.approx(
        -0.25, abs=0.01
    )
    assert (b["drifted"], b["direction"]) == (True, "up")
    assert c["drifted"] is False and c["direction"] is None and c["p"] == 1.0
    assert c["share_change_ci95"] == [0.0, 0.0]
    assert a["count_2019"] + 1 == 80 and a["count_2025"] == 40  # 1 of the 2019 "a" rows invalid
    assert all(x["p_holm"] >= x["p"] for x in lines.values())


def test_confidence_by_category_needs_enough_rows():
    rows = rows_for(30, ["a", "a", "b", "b"], ["a", "a", "b", "b"])
    for r in rows:
        if r["period_year"] == 2025 and r["category"] == "a":
            r["chosen_confidence"] = 0.7
    lines = {x["category"]: x for x in confidence_by_category(rows, n_boot=200)}
    a = lines["a"]
    assert (a["rows_2019"], a["rows_2025"]) == (60, 60)
    assert a["mean_2019"] == pytest.approx(0.9) and a["change"] == pytest.approx(-0.2)
    assert a["change_ci95"] == pytest.approx([-0.2, -0.2])
    few = confidence_by_category(rows_for(3, ["a"] * 4, ["a"] * 4), n_boot=50)
    assert "change" not in few[0] and few[0]["rows_2019"] == 12  # below the minimum


# ---------------------------------------------------------------- the Evidently helpers


def test_columns_pick_numerical_category_and_theme_flags():
    names = ["para_id", "cik", "n_words", "digit_word_share", "chosen_confidence", "category",
             "theme_pandemic", "theme_climate", "valid", "period_year"]  # fmt: skip
    numerical, categorical = columns(names)
    assert numerical == ["n_words", "digit_word_share", "chosen_confidence"]
    assert categorical == ["category", "theme_climate", "theme_pandemic"]


def test_column_results_read_p_values_and_distances():
    metrics = [
        {"metric_id": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 2, "share": 0.4}},
        {"metric_id": "ValueDrift(column=n_words,method=K-S p_value,threshold=0.05)",
         "value": 0.01},
        {"metric_id": "ValueDrift(column=theme_climate,method=Z-test p_value,threshold=0.05)",
         "value": 0.4},
        {"metric_id": "ValueDrift(column=chosen_confidence,method=Wasserstein distance (normed),"
                      "threshold=0.1)", "value": 0.12},
        {"metric_id": "ValueDrift(column=category,method=Jensen-Shannon distance,threshold=0.1)",
         "value": 0.05},
    ]  # fmt: skip
    out = {r["column"]: r for r in column_results(metrics)}
    assert out["n_words"]["drifted"] is True and out["n_words"]["score_is_p_value"] is True
    assert out["theme_climate"]["drifted"] is False
    assert out["chosen_confidence"]["drifted"] is True  # distance at or above the threshold
    assert out["category"]["drifted"] is False and out["category"]["threshold"] == 0.1
    assert drifted_share(metrics) == {"metric": "DriftedColumnsCount(drift_share=0.5)",
                                      "count": 2, "share": 0.4}  # fmt: skip
    assert column_results([{"metric_id": "ValueDrift(column=x)", "value": "n/a"}]) == []


def test_column_results_turn_numpy_scores_into_plain_json_values():
    import json

    metrics = [{"metric_id": "ValueDrift(column=n_words,method=K-S p_value,threshold=0.05)",
                "value": np.float64(0.01)}]  # fmt: skip
    (out,) = column_results(metrics)
    assert out["drifted"] is True and type(out["drifted"]) is bool
    assert json.loads(json.dumps(out))["score"] == 0.01


def test_year_profile_describes_each_year():
    import pandas as pd

    frame = pd.DataFrame(
        {"period_year": [2019, 2019, 2025, 2025], "n_words": [40, 60, 100, 120],
         "digit_word_share": [0.0, 0.1, 0.2, 0.2], "chosen_confidence": [0.9, None, 0.8, 0.6],
         "category": ["a", "invalid", "a", "b"], "theme_pandemic": [0, 0, 1, 0]}
    )  # fmt: skip
    p = year_profile(frame)
    assert p["2019"]["n_words_mean"] == 50.0 and p["2025"]["n_words_median"] == 110.0
    assert p["2019"]["chosen_confidence_mean"] == 0.9 and p["2019"]["invalid"] == 1
    assert p["2025"]["chosen_confidence_mean"] == 0.7
    assert (
        p["2019"]["theme_share"] == {"pandemic": 0.0}
        and p["2025"]["theme_share"]["pandemic"] == 0.5
    )
