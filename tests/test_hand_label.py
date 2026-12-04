"""FL-M8 T4: the hand-label tool is blind, reproducible, resumable and enforces the 7-day gap."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from filinglens.extract import hand_label as hl

T0 = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
SILVER = {  # sentinel values: none of them may ever be shown or written
    "category": "zz_silver_category",
    "severity": 2,
    "first_seen_year": 1999,
    "check_model": "zz_check_model",
    "check_category": "zz_check_category",
    "check_severity": 3,
    "check_first_seen_year": 1998,
    "label_source": "zz_label_source",
    "models_agree_category": False,
    "sampled_as": "zz_sampled_as",
}


def make_gold(tmp_path, n_per_split=(20, 10, 10)):
    gold = tmp_path / "gold"
    gold.mkdir()
    k = 0
    for split, n in zip(hl.SPLITS, n_per_split, strict=True):
        rows = []
        for _ in range(n):
            text = f"Paragraph {k}: our suppliers may fail to deliver components on time."
            rows.append({
                "para_id": f"acc-{k:03d}", "task_no": k, "cik": 1000 + k, "ticker": f"T{k}",
                "sector": "retail", "period_year": 2020 + k % 5, "split": split,
                "heading": f"Heading {k}", "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(), **SILVER,
            })  # fmt: skip
            k += 1
        (gold / f"risk_paragraphs.{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    return gold


def scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def run(gold, pass_no, answers, now=T0, printed=None):
    printed = [] if printed is None else printed
    return hl.label_pass(
        pass_no, ask=scripted(answers), now=lambda: now, out=printed.append,
        gold=gold, human=gold / "human", clock=iter(range(0, 10_000, 3)).__next__,
    )  # fmt: skip


def one_label(category="1", severity="2", unsure="", note=""):
    return [category, severity, unsure, note, ""] if category not in ("12", "not_a_risk") else [
        category, unsure, note, ""]  # fmt: skip


def test_sample_is_ten_percent_rounded_up_and_reproducible():
    ids = [f"p{i}" for i in range(327)]
    a = hl.draw_sample(ids)
    assert len(a) == 33 and len(set(a)) == 33
    assert hl.draw_sample(list(reversed(ids))) == a  # order of input doesn't matter
    assert hl.draw_sample(ids, seed="other") != a


def test_two_passes_use_different_orders():
    ids = [f"p{i}" for i in range(33)]
    one, two = hl.pass_order(ids, 1), hl.pass_order(ids, 2)
    assert sorted(one) == sorted(two) == sorted(ids) and one != two


def test_views_keep_only_shown_fields(tmp_path):
    views = hl.load_views(make_gold(tmp_path))
    assert len(views) == 40
    for v in views.values():
        assert set(v) == {*hl.VIEW_KEYS, "split", "text_sha256"}


def test_write_sample_once_and_refuse_a_different_one(tmp_path):
    gold = make_gold(tmp_path)
    path = hl.write_sample(gold, gold / "human")
    sample = json.loads(path.read_text())
    assert sample["size"] == 4 and sample["population"] == 40
    assert set(sample["rows"][0]) == {"para_id", "split", "text_sha256"}
    hl.write_sample(gold, gold / "human")  # same draw: fine
    path.write_text(path.read_text().replace(sample["rows"][0]["para_id"], "acc-999"))
    with pytest.raises(hl.Stop, match="differs"):
        hl.write_sample(gold, gold / "human")


def test_pass_is_blind_resumable_and_writes_confirmed_labels(tmp_path):
    gold = make_gold(tmp_path)
    hl.write_sample(gold, gold / "human")
    printed = []
    first = [
        *("13", "x", "1", "4", "2", "", ""),  # bad keys are asked again; macro_market, sev 2
        "",  # save
        *("12", "y", "garbled text", "n"),  # not_a_risk, then rejected at save: asked again
        *("not_a_risk", "", "", ""),  # saved
        "q",
    ]
    assert run(gold, 1, first, printed=printed) == 2
    path = gold / "human" / "relabel_pass1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["category"] for r in rows] == ["macro_market", "not_a_risk"]
    assert rows[0]["severity"] == 2 and rows[1]["severity"] is None
    assert rows[1]["note"] == "" and rows[0]["unsure"] is False
    assert set(rows[0]) == {"para_id", "pass", "category", "severity", "unsure", "note",
                            "labeled_utc", "seconds", "guide_version"}  # fmt: skip
    shown = "\n".join(printed) + path.read_text()
    assert "zz_" not in shown and "1999" not in shown and "1998" not in shown

    rest = one_label("3", "1", "y", "two risks") + one_label("11", "3")
    assert run(gold, 1, rest) == 2  # resumes at the first unlabeled paragraph
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["para_id"] for r in rows}) == 4
    assert rows[2]["unsure"] is True and rows[2]["note"] == "two risks"
    assert run(gold, 1, []) == 0  # complete: nothing asked


def test_pass_two_waits_seven_days_and_needs_pass_one_complete(tmp_path):
    gold = make_gold(tmp_path)
    hl.write_sample(gold, gold / "human")
    with pytest.raises(hl.Stop, match="pass 1 isn't finished"):
        run(gold, 2, [], now=T0 + timedelta(days=30))
    run(gold, 1, one_label() * 4)
    with pytest.raises(hl.Stop, match="pass 2 can start at"):
        run(gold, 2, [], now=T0 + timedelta(days=7) - timedelta(seconds=1))
    printed = []
    assert run(gold, 2, ["q"], now=T0 + timedelta(days=7), printed=printed) == 0
    assert "macro_market, severity" not in "\n".join(printed)  # pass-1 labels never shown
    assert hl.status(gold / "human")["pass2_earliest_utc"] == (T0 + timedelta(days=7)).isoformat()


def test_changed_text_stops_the_pass(tmp_path):
    gold = make_gold(tmp_path)
    path = hl.write_sample(gold, gold / "human")
    sample = json.loads(path.read_text())
    sample["rows"][0]["text_sha256"] = "0" * 64
    path.write_text(json.dumps(sample))
    with pytest.raises(hl.Stop, match="text changed"):
        run(gold, 1, [])
