"""FL-M8 T11: the re-label report, on made-up rows only (written before pass 2 existed)."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from filinglens.eval import relabel_report as rr
from filinglens.extract import hand_label as hl

T1 = datetime(2026, 12, 5, 23, 0, tzinfo=UTC)
CATS = ["regulatory_legal", "operations_supply", "financial_capital", "not_a_risk"]


def lab(category, severity="auto"):
    if severity == "auto":
        severity = None if category == "not_a_risk" else 2
    return {"category": category, "severity": severity}


def pass_rows(ids, labels, start, pass_no):
    return {
        pid: {
            "para_id": pid,
            "pass": pass_no,
            **lab_,
            "unsure": False,
            "note": "",
            "labeled_utc": (start + timedelta(minutes=k)).isoformat(timespec="seconds"),
            "seconds": 30.0 + k,
            "guide_version": "1.0",
        }
        for k, (pid, lab_) in enumerate(zip(ids, labels, strict=True))
    }


def make(n=12):
    ids = [f"p{i:02d}" for i in range(n)]
    sample = [{"para_id": p, "split": "train", "text_sha256": "x"} for p in ids]
    labels = [lab(CATS[i % 4]) for i in range(n)]
    silver = {
        p: {
            **lab_,
            "check_category": lab_["category"],
            "check_severity": lab_["severity"],
            "check_model": "Qwen/Qwen3-4B-AWQ",
        }
        for p, lab_ in zip(ids, labels, strict=True)
    }
    return ids, sample, labels, silver


def test_identical_passes_give_kappa_one_with_a_point_interval():
    ids, sample, labels, silver = make()
    p1 = pass_rows(ids, labels, T1, 1)
    p2 = pass_rows(ids, labels, T1 + timedelta(days=8), 2)
    rep = rr.build_report(sample, p1, p2, silver, n=200)
    cat = rep["intra_rater_pass1_vs_pass2"]["category"]
    assert cat["observed_agreement"]["value"] == 1.0
    assert cat["kappa"]["value"] == 1.0 and cat["kappa"]["ci95"] == [1.0, 1.0]
    assert rep["hand_vs_silver"]["secondary_pass1_vs_check_labeler"]["rows_valid"] == len(ids)
    assert rep["passes"]["gap_hours"] >= 7 * 24


def test_kappa_matches_the_hand_written_function_on_a_known_case():
    ids, sample, labels, silver = make()
    other = [lab("regulatory_legal") if i % 3 == 0 else labels[i] for i in range(len(ids))]
    p1 = pass_rows(ids, labels, T1, 1)
    last1 = T1 + timedelta(minutes=len(ids) - 1)
    p2 = pass_rows(ids, other, last1 + hl.MIN_GAP, 2)  # exactly 7 days: allowed
    rep = rr.build_report(sample, p1, p2, silver, n=200)
    want = rr.cohen_kappa(
        [x["category"] for x in labels], [x["category"] for x in other], labels=hl.CATEGORIES
    )
    assert rep["intra_rater_pass1_vs_pass2"]["category"]["kappa"]["value"] == round(want, 4)
    low, high = rep["intra_rater_pass1_vs_pass2"]["category"]["kappa"]["ci95"]
    assert low <= round(want, 4) <= high


def test_undefined_kappa_is_null_with_reason_and_skipped_resamples_are_counted():
    same = ["regulatory_legal"] * 10
    out = rr.bootstrap(same, same, lambda a, b: rr.cohen_kappa(a, b, labels=hl.CATEGORIES), n=50)
    assert out["value"] is None and out["reason"] == rr.UNDEFINED
    assert out["ci95"] is None
    assert out["resamples_skipped_undefined"] == 50 and out["resamples_used"] == 0


def test_bootstrap_is_reproducible_and_seed_dependent():
    a = ["a", "b", "a", "c", "b", "a", "c", "a"]
    b = ["a", "b", "b", "c", "a", "a", "c", "c"]
    one = rr.bootstrap(a, b, rr.observed_agreement, n=300)
    assert one == rr.bootstrap(a, b, rr.observed_agreement, n=300)
    assert one["ci95"] != rr.bootstrap(a, b, rr.observed_agreement, n=300, seed=1)["ci95"]


def test_severity_uses_only_rows_where_both_sides_gave_one_and_fixed_order():
    a = [
        lab("regulatory_legal", 1),
        lab("regulatory_legal", 3),
        lab("not_a_risk"),
        lab("operations_supply", 1),
    ]
    b = [
        lab("regulatory_legal", 3),
        lab("regulatory_legal", 1),
        lab("operations_supply", 2),
        lab("operations_supply", 1),
    ]
    sev = rr.compare(a, b, n=50)["severity"]
    assert sev["rows_with_both"] == 3
    # the fixed order (1, 2, 3) keeps 1-vs-3 the largest miss although no 2 appears
    want = rr.cohen_kappa([1, 3, 1], [3, 1, 1], labels=(1, 2, 3), weights="quadratic")
    assert sev["kappa_quadratic"]["value"] == round(want, 4)


def test_check_labeler_rows_that_are_invalid_are_left_out():
    ids, sample, labels, silver = make()
    silver[ids[0]]["check_category"] = "invalid"
    silver[ids[1]]["check_category"] = None
    silver[ids[2]]["check_severity"] = None  # a risk category without a severity
    p1 = pass_rows(ids, labels, T1, 1)
    p2 = pass_rows(ids, labels, T1 + timedelta(days=8), 2)
    sec = rr.build_report(sample, p1, p2, silver, n=50)["hand_vs_silver"][
        "secondary_pass1_vs_check_labeler"
    ]
    assert sec["rows_valid"] == len(ids) - 3 and sec["rows"] == len(ids) - 3


def test_confusion_counts_every_row_once():
    a = ["regulatory_legal", "regulatory_legal", "not_a_risk"]
    b = ["regulatory_legal", "financial_capital", "not_a_risk"]
    table = rr.confusion(a, b)
    assert table == {
        "regulatory_legal": {"regulatory_legal": 1, "financial_capital": 1},
        "not_a_risk": {"not_a_risk": 1},
    }
    assert sum(sum(c.values()) for c in table.values()) == 3


def test_passes_closer_than_seven_days_are_refused():
    ids, sample, labels, silver = make()
    p1 = pass_rows(ids, labels, T1, 1)
    p2 = pass_rows(ids, labels, T1 + timedelta(days=6), 2)
    with pytest.raises(rr.ReportError, match="7 days"):
        rr.build_report(sample, p1, p2, silver, n=10)


@pytest.mark.parametrize(
    "bad, msg",
    [
        ("duplicate", "two rows"),
        ("missing", "missing"),
        ("category", "unknown category"),
        ("severity_on_not_a_risk", "severity"),
        ("severity_missing", "severity"),
    ],
)
def test_load_pass_rejects_rows_that_break_the_rule(tmp_path, bad, msg):
    ids, _, labels, _ = make(4)
    rows = list(pass_rows(ids, labels, T1, 1).values())
    if bad == "duplicate":
        rows.append(rows[0])
    elif bad == "missing":
        rows.pop()
    elif bad == "category":
        rows[0]["category"] = "zz"
    elif bad == "severity_on_not_a_risk":
        rows[3]["severity"] = 2  # CATS[3] is not_a_risk
    else:
        rows[0]["severity"] = None
    path = tmp_path / "relabel_pass1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(rr.ReportError, match=msg):
        rr.load_pass(path, ids)


def test_main_end_to_end_on_a_made_up_gold_set(tmp_path):
    gold, human = tmp_path / "gold", tmp_path / "gold" / "human"
    human.mkdir(parents=True)
    ids, sample = [], []
    for s, split in enumerate(hl.SPLITS):
        rows = []
        for k in range(4):
            pid, text = f"{split}-{k}", f"Made-up paragraph {split} {k}."
            sha = hashlib.sha256(text.encode()).hexdigest()
            rows.append(
                {
                    "para_id": pid,
                    "ticker": "T",
                    "sector": "retail",
                    "period_year": 2020,
                    "heading": "",
                    "text": text,
                    "text_sha256": sha,
                    "split": split,
                    **lab(CATS[(k + s) % 4]),
                    "check_category": CATS[k % 4],
                    "check_severity": None if CATS[k % 4] == "not_a_risk" else 1,
                    "check_model": "Qwen/Qwen3-4B-AWQ",
                }
            )
            ids.append(pid)
            sample.append({"para_id": pid, "split": split, "text_sha256": sha})
        (gold / f"risk_paragraphs.{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    (human / "relabel_sample.json").write_text(json.dumps({"rows": sample}))
    labels = [lab(CATS[i % 4]) for i in range(len(ids))]
    for n, start in ((1, T1), (2, T1 + timedelta(days=7, hours=1))):
        rows = pass_rows(ids, labels, start, n).values()
        hl.pass_path(human, n).write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "relabel_agreement.json"
    rr.main(["--gold", str(gold), "--human", str(human), "--out", str(out), "--n", "100"])
    rep = json.loads(out.read_text())
    assert rep["sample_rows"] == len(ids) and rep["bootstrap"]["resamples"] == 100
    assert rep["intra_rater_pass1_vs_pass2"]["category"]["kappa"]["value"] == 1.0
    assert "Made-up paragraph" not in out.read_text()  # no paragraph text in the report
