"""FL-M8 T8: DPO pairs come from train rows the student gets wrong, silver first, guarded."""

import json

import pytest

from filinglens.extract.silver_label import check
from filinglens.train import dpo_data as dd


def answer(category="macro_market", severity=2, year=2019, rationale="r"):
    return {
        "rationale": rationale,
        "category": category,
        "severity": severity,
        "first_seen_year": year,
        "unsure": False,
    }


def example(i, source, category="macro_market", year=2020, cik=1):
    user = f"Company: T{i} (retail). Paragraph's fiscal year: {year}.\nHeading..."
    return {
        "id": f"{source}-{i}",
        "source": source,
        "cik": cik,
        "category": category,
        "prompt": [{"role": "system", "content": "rules"}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": dd.compact(answer(category))}],
    }


def test_compact_matches_the_sft_completion_format():
    a = answer() | {"extra": 1}
    text = dd.compact({"unsure": False, **a})
    assert text.startswith('{"rationale":"r","category":"macro_market"')
    assert " " not in text.replace("macro_market", "") and "extra" not in text


def test_period_year_is_read_from_the_user_message():
    assert dd.period_year(example(0, "silver", year=2022)["prompt"]) == 2022
    with pytest.raises(ValueError):
        dd.period_year([{"role": "user", "content": "no year here"}])


def test_candidates_are_all_silver_then_a_teacher_slice():
    silver = [example(i, "silver") for i in range(3)]
    teacher = [example(i, "teacher") for i in range(10)]
    rows = dd.select_candidates(silver, teacher, start=4, n=3)
    assert [r["id"] for r in rows] == [
        "silver-0",
        "silver-1",
        "silver-2",
        "teacher-4",
        "teacher-5",
        "teacher-6",
    ]
    assert rows[3]["teacher_row"] == 4 and "category" not in rows[0]


def test_judge_wrong_category_rule_break_and_invalid_json():
    c = example(0, "silver", category="macro_market", year=2020)
    right = dd.judge(c, json.dumps(answer("macro_market")), check)
    assert right["qualifies"] is False
    wrong = dd.judge(c, json.dumps(answer("people")), check)
    assert wrong["qualifies"] and wrong["student_category"] == "people"
    assert wrong["rejected"] == dd.compact(answer("people"))  # re-serialized compactly
    late = dd.judge(c, json.dumps(answer("macro_market", year=2024)), check)
    assert late["qualifies"] and late["problems"]  # first-seen after the paragraph's year
    broken = dd.judge(c, '{"rationale": "cut off', check)
    assert broken["qualifies"] and broken["rejected"] == '{"rationale": "cut off'


def test_build_takes_silver_first_then_teacher_until_n():
    cands = [example(i, "silver") for i in range(3)] + [example(i, "teacher") for i in range(5)]
    wrong = {"silver-0", "silver-2", "teacher-1", "teacher-2", "teacher-4"}
    judged = {
        c["id"]: dd.judge(
            c, json.dumps(answer("people" if c["id"] in wrong else "macro_market")), check
        )
        for c in cands
    }
    pairs = dd.build_pairs(cands, judged, n_pairs=4)
    assert [p["id"] for p in pairs] == ["silver-0", "silver-2", "teacher-1", "teacher-2"]
    p = pairs[0]
    assert p["chosen_category"] == "macro_market" and p["rejected_category"] == "people"
    assert p["chosen"][0]["content"] != p["rejected"][0]["content"]
    assert set(p) >= {"prompt", "chosen", "rejected"}
    with pytest.raises(dd.Stop, match="only 5 qualifying rows"):
        dd.build_pairs(cands, judged, n_pairs=6)


def test_guards_refuse_leaks():
    pair = {"id": "x", "cik": 7, "chosen": [1], "rejected": [2]}
    assert (
        dd.guard([pair], train_ciks={7}, heldout_ids=set())["pairs_from_non_train_companies"] == 0
    )
    with pytest.raises(dd.Stop):
        dd.guard([pair], train_ciks={8}, heldout_ids=set())
    with pytest.raises(dd.Stop):
        dd.guard([pair], train_ciks={7}, heldout_ids={"x"})
    with pytest.raises(dd.Stop):
        dd.guard([pair | {"rejected": [1]}], train_ciks={7}, heldout_ids=set())


def test_candidates_and_build_end_to_end(tmp_path):
    sft, out, gold, bench = (tmp_path / d for d in ("sft", "dpo", "gold", "bench"))
    sft.mkdir()
    gold.mkdir()
    silver = [example(i, "silver", cik=1) for i in range(2)]
    teacher = [example(i, "teacher", cik=2) for i in range(2000)]
    dd.write_jsonl(sft / "silver.jsonl", silver)
    dd.write_jsonl(sft / "teacher.jsonl", teacher)
    (gold / "splits.csv").write_text("cik,split\n1,train\n2,train\n3,dev\n")
    for split in ("dev", "test"):
        (gold / f"risk_paragraphs.{split}.jsonl").write_text(json.dumps({"para_id": "d"}) + "\n")
    common = ["--sft", str(sft), "--out", str(out), "--gold", str(gold), "--bench", str(bench)]
    dd.main(["candidates", "--teacher-n", "10", *common])
    cands = dd.read_jsonl(out / "candidates.jsonl")
    assert len(cands) == 12 and cands[2]["teacher_row"] == 1800
    student = [
        {"id": c["id"], "raw": json.dumps(answer("people" if i % 2 else "macro_market"))}
        for i, c in enumerate(cands)
    ]
    dd.write_jsonl(out / "student.jsonl", student)
    dd.main(["build", "--n-pairs", "4", *common])
    stats = json.loads((bench / "dpo_data.json").read_text())
    assert stats["pairs"] == 4 and stats["by_source"]["silver"]["pairs"] == 1
    assert stats["by_source"]["silver"]["qualifying"] == 1
    assert set(json.loads((out / "MANIFEST.json").read_text())["files"]) == {
        "candidates.jsonl",
        "student.jsonl",
        "pairs.jsonl",
    }
    with pytest.raises(SystemExit):
        dd.main(["candidates", "--teacher-from", "1500", *common])
