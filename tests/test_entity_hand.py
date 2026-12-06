"""FL-M8 T7: the entity hand-check hides the automatic verdict, resumes, and scores correctly."""

import csv
import json
from datetime import UTC, datetime

import pytest

from filinglens.extract import entity_hand as eh

FIELDS = ["sample", "query", "gold_cik", "pred_cik", "matched_name", "method", "score", "margin",
          "gold_in_reference", "correct"]  # fmt: skip


def make_pairs(tmp_path, n_all=4, n_non=1, wrong=(1,)):
    rows = []
    for i in range(n_all + n_non):
        sample = "all_matches" if i < n_all else "non_exact_matches"
        bad = i in wrong
        rows.append({
            "sample": sample, "query": f"ACME {i} INC", "gold_cik": str(100 + i),
            "pred_cik": str(900 + i if bad else 100 + i), "matched_name": f"Acme {i}, Inc.",
            "method": "zz_method", "score": "0.123456", "margin": "0.654321",
            "gold_in_reference": "True", "correct": str(not bad),
        })  # fmt: skip
    path = tmp_path / "pairs.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def run(tmp_path, pairs, answers, printed=None):
    printed = [] if printed is None else printed
    return eh.run_check(
        "author", ask=scripted(answers), out=printed.append,
        now=lambda: datetime(2026, 12, 6, 15, 0, tzinfo=UTC),
        pairs=pairs, verdicts=tmp_path / "verdicts.jsonl",
    )  # fmt: skip


YES = ["y", "y", "", "", ""]  # registrant y, company y, not unsure, no note, save


def test_wilson_matches_fl_m2_numbers():
    assert eh.wilson(97, 100) == [0.9155, 0.9897]
    assert eh.wilson(2, 2) == [0.3424, 1.0]


def test_view_hides_the_automatic_verdict(tmp_path):
    rows = eh.load_rows(make_pairs(tmp_path))
    assert len({r["pair_id"] for r in rows}) == 5
    shown = eh.render(eh.view(rows[0]), 1, 5)
    for hidden in ("zz_method", "0.123456", "0.654321", "correct", "True"):
        assert hidden not in shown
    assert "ACME 0 INC" in shown and "https://www.sec.gov/edgar/browse/?CIK=100" in shown


def test_check_is_resumable_and_writes_confirmed_verdicts(tmp_path):
    pairs = make_pairs(tmp_path)
    printed = []
    first = ["x", "y", "n", "y", "renamed 2021", "n",  # rejected at save: asked again
             "n", "n", "", "", "", "q"]  # fmt: skip
    assert run(tmp_path, pairs, first, printed=printed) == 1
    rows = [json.loads(x) for x in (tmp_path / "verdicts.jsonl").read_text().splitlines()]
    assert rows[0]["registrant"] is False and rows[0]["company"] is False
    assert rows[0]["checker"] == "author" and rows[0]["note"] == ""
    assert "zz_method" not in "\n".join(printed)
    assert run(tmp_path, pairs, YES * 4) == 4
    assert run(tmp_path, pairs, []) == 0
    with pytest.raises(eh.Stop):
        eh.run_check("robot", pairs=pairs, verdicts=tmp_path / "v.jsonl")


def test_score_counts_precision_and_the_two_by_two(tmp_path):
    pairs = make_pairs(tmp_path, wrong=(1,))
    verdicts = tmp_path / "verdicts.jsonl"
    rows = eh.load_rows(pairs)
    with verdicts.open("w") as f:
        for r in rows:
            wrong = r["correct"] == "False"
            # the hand check agrees with the CIK check, except it calls the wrong pair a successor
            f.write(json.dumps({"pair_id": r["pair_id"], "sample": r["sample"], "query": r["query"],
                                "gold_cik": r["gold_cik"], "pred_cik": r["pred_cik"],
                                "registrant": not wrong, "company": True, "unsure": wrong,
                                "note": "successor" if wrong else "", "checker": "author",
                                "checked_utc": "2026-12-06T15:00:00+00:00"}) + "\n")  # fmt: skip
    res = eh.score(pairs, verdicts, tmp_path / "out.json")
    allm = res["all_matches"]
    assert allm["pairs"] == 4
    assert allm["cik_check"]["correct"] == 3 and allm["hand_registrant"]["yes"] == 3
    assert allm["hand_company"]["yes"] == 4 and allm["hand_company"]["precision"] == 1.0
    table = allm["registrant_vs_cik"]
    assert table["hand_True_cik_True"] == 3 and table["hand_False_cik_False"] == 1
    assert table["hand_True_cik_False"] == 0 and table["hand_False_cik_True"] == 0
    assert [d["query"] for d in allm["differences"]] == ["ACME 1 INC"]
    assert res["non_exact_matches"]["pairs"] == 1
    assert json.loads((tmp_path / "out.json").read_text())["rule"] == eh.RULE


def test_score_refuses_incomplete_verdicts(tmp_path):
    pairs = make_pairs(tmp_path)
    run(tmp_path, pairs, YES * 2 + ["q"])
    with pytest.raises(eh.Stop, match="one verdict per pair"):
        eh.score(pairs, tmp_path / "verdicts.jsonl", tmp_path / "out.json")
