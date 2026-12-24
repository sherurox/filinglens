"""The chatbot test: number clean-up, resuming, clipboard mistakes, scoring with the crew's R1."""

import json
import re

import pytest

from filinglens.agents.questions import load_questions
from filinglens.eval.chatbot_test import answerable, ask, clean, read_answers, score


def question(qid: str) -> dict:
    return next(q for q in answerable() if q["qid"] == qid)


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("$1.85B", "$1.85 billion"),
        ("$1.85 bn, up", "$1.85 billion, up"),
        ("**$325M**", "$325 million"),
        ("$1,846.7\u00a0million", "$1,846.7 million"),
        ("3M said 5 months", "3 million said 5 months"),  # a known limit: the company 3M
        ("10-K, 38.3%", "10-K, 38.3%"),
    ],
)
def test_clean_changes_only_how_numbers_are_written(raw, cleaned):
    assert clean(raw) == cleaned


def test_the_26_answerable_questions_are_asked_as_they_are():
    qs = answerable()
    assert len(qs) == 26 and len(load_questions("test", allow_test=True)) == 30
    assert all(q["question"].isascii() for q in qs)  # clip.exe gets plain ASCII


def test_ask_saves_resumes_and_refuses_a_wrong_clipboard(tmp_path):
    path = tmp_path / "a.jsonl"
    qs = answerable()[:3]
    board, on_board = [], []
    good = [f"Answer {i}: revenue was $1.85 billion in that fiscal year." for i in range(3)]
    # the question itself, something too short, then the answer; for the second question first the
    # old answer again
    board += [qs[0]["question"], "ok", good[0], good[0], good[1]]
    keys = iter(["", "", "", "", "", "q"])
    saved = ask(qs, "M", path, on_board.append, lambda: board.pop(0), lambda _: next(keys))
    assert saved == 2 and [r["answer"] for r in read_answers(path).values()] == good[:2]
    assert ask(qs, "M", path, on_board.append, lambda: good[2], lambda _: "") == 1
    assert on_board == [q["question"] for q in [*qs, qs[2]]]
    assert len(path.read_text().splitlines()) == 3


def test_score_uses_the_crews_rule_and_the_review():
    qs = [question("test-001"), question("test-024"), question("test-025")]
    answers = {
        "test-001": "Revenue rose from **$1.85B** to $3.56B. https://www.sec.gov/Archives/x",
        "test-024": "Target's revenue grew about 15%. See https://example.com",
        "test-025": "Revenue went from 42,294 to 39,121 (in millions).",
    }
    rows = {k: {"answer": v, "model": "M"} for k, v in answers.items()}
    out = score(qs, rows, {})
    assert [r["pass"] for r in out["rows"]] == [True, False, False]
    assert (out["with_sec_link"], out["with_any_link"]) == (1, 2)
    out = score(qs, rows, {"test-025": "table", "test-001": "ignored: it passed"})
    assert out["asked_figures_given"]["pass"] == 2 and out["changed_by_review"] == 1


def test_the_rule_file_names_what_the_code_uses():
    rule = json.loads(open("bench/m10_chatbot_rule.json").read())
    assert "agents.score.r1" in rule["scoring"]["primary"]
    crew = json.load(open("bench/halluc_test.json"))["summary"]["r1_asked_figures_stated"]
    good = crew["after"]["answerable"]
    said = re.search(r"\((\d+) of (\d+)\)", rule["compared_with"])
    assert said and [int(g) for g in said.groups()] == [good["pass"], good["of"]]
