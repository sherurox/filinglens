"""Hallucination check: one yardstick, three classes per figure; the two systems (FL-M7 T1)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from filinglens.agents.numbers import find_figures
from filinglens.eval.hallucination import (
    add_r1,
    before_one,
    classify,
    crew_texts,
    financials,
    run_before,
    same_number,
    score_question,
    summarize,
    valid_years,
    yardstick,
)


def entry(fy: int, rev: float, op: float) -> dict:
    return {
        "fiscal_year": fy,
        "figures": {
            "revenue": {"value": rev, "first_reported_value": rev},
            "operating_income": {"value": op, "first_reported_value": op},
        },
        "derived": {"operating_margin": {"value": op / rev, "of": ["operating_income", "revenue"]}},
    }


FIN = {
    "company": {"ticker": "DAL"},
    "years": [entry(2023, 58_048_000_000.0, 4_133_000_000.0)],  # margin 7.12%
    "growth": [],
}
ALLOWED = yardstick([FIN])
INPUTS = (
    "Company: DAL\nQuestion: How exposed is DAL to fuel prices?\n\nExcerpts:\n"
    "[1] FY2023. Fuel. A 10.4% rise in fuel prices would raise annual costs by about $1.1 billion."
)


def first(text: str):
    (fig,) = find_figures(text)
    return fig


def test_each_figure_is_matched_in_excerpts_or_unsupported():
    answer = (
        "Revenue was $58.05 billion [F1] with a 7.1% operating margin [F1]. A 10% fuel rise "
        "adds about $1.1 billion [1]; fuel costs rose $3.4 billion."
    )
    out = classify(answer, ALLOWED, INPUTS)
    assert [(i["text"], i["class"]) for i in out["items"]] == [
        ("$58.05 billion", "matched"),
        ("7.1%", "matched"),
        ("10%", "in_excerpts"),  # rounds the excerpt's 10.4%
        ("$1.1 billion", "in_excerpts"),
        ("$3.4 billion", "unsupported"),
    ]
    assert (out["figures"], out["failing"], out["in_excerpts"], out["unsupported"]) == (5, 3, 2, 1)
    assert out["matched"] == 2


def test_rounding_goes_one_way_from_the_answer():
    src = first("a 10.4% rise")
    assert same_number(first("10%"), src)  # 0.104 lies in [0.095, 0.105]
    assert not same_number(first("11%"), src)
    assert not same_number(first("10.0%"), src)  # more digits written, tighter interval


def test_unit_families_and_bare_numbers():
    assert not same_number(first("$10 million"), first("10%"))  # money is not a share
    assert same_number(first("3 percentage points"), first("3%"))  # both shares
    assert same_number(first("3 hubs"), first("3 airports"))  # bare with bare
    assert not same_number(first("4 hubs"), first("$4 billion"))  # bare only at its own scale
    assert same_number(first("5%"), first("-5%"))  # a quoted decline keeps its number


def test_a_matched_figure_wins_even_if_it_is_also_in_the_inputs():
    out = classify("Revenue was $58.05 billion.", ALLOWED, "Revenue was $58.05 billion.")
    assert out["items"][0]["class"] == "matched" and out["failing"] == 0


def test_no_figures_and_no_inputs():
    assert classify("The excerpts don't say [1].", ALLOWED, INPUTS) == {
        "figures": 0,
        "failing": 0,
        "matched": 0,
        "in_excerpts": 0,
        "unsupported": 0,
        "items": [],
    }
    out = classify("Costs rose 12%.", ALLOWED, "")
    assert out["unsupported"] == 1


@pytest.mark.parametrize("text", ["FY2023", "Item 1A", "10-K", "December 31, 2023", "[2]"])
def test_non_figures_in_the_inputs_never_ground_anything(text):
    assert find_figures(text) == []


# ---------------------------------------------------------------- piece 2: the two systems


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_queries(self, questions):
        self.seen.extend(questions)
        return [[1.0, 0.0]]


class FakeDb:
    def __init__(self, empty: set[int] = frozenset()) -> None:
        self.searches: list[tuple] = []
        self.empty = empty

    def search(self, cik, vector, years, depth):
        self.searches.append((cik, years, depth))
        if cik in self.empty:
            return []
        return [
            {"chunk_id": f"{cik}-{i}", "period_year": 2023, "accession": f"acc-{cik}",
             "heading": "Fuel", "text": f"A 10.4% rise in fuel costs ({cik}, {i}).",
             "dense_score": 0.9 - i / 100}
            for i in range(8)
        ]  # fmt: skip


class FakeTools:
    CIKS = {"DAL": 27904, "UAL": 100517}

    def __init__(self, empty: set[int] = frozenset()) -> None:
        self.embedder, self.db = FakeEmbedder(), FakeDb(empty)
        self.financials_calls: list[tuple] = []

    def company(self, ticker):
        return SimpleNamespace(cik=self.CIKS[ticker], ticker=ticker)

    def get_financials(self, ticker, years):
        self.financials_calls.append((ticker, years))
        return FIN | {"company": {"ticker": ticker}}


class FakeLlm:
    def __init__(self, replies) -> None:
        self.replies, self.calls = list(replies), []

    async def chat(self, conv, schema, max_tokens):
        self.calls.append((conv, schema, max_tokens))
        text, error = self.replies.pop(0)
        return SimpleNamespace(text=text, error=error)


def question(qid="dev-001", tickers=("DAL",), years=(2023,), template="growth"):
    return {
        "qid": qid,
        "template": template,
        "answerable": True,
        "question": "How exposed is it to fuel prices?",
        "companies": [{"ticker": t} for t in tickers],
        "fiscal_years": list(years),
    }


def test_before_uses_the_fl_m5_prompt_top_5_and_the_api_token_limit():
    tools, llm = FakeTools(), FakeLlm([("Fuel rose 10% [1].", None)])
    rec = asyncio.run(before_one(tools, llm, question()))
    assert rec["status"] == "answered" and rec["answer"] == "Fuel rose 10% [1]."
    assert tools.db.searches == [(27904, None, 5)]  # all years, top 5, no reranker
    assert len(rec["chunk_ids"]) == 5 and rec["gemini_calls"] == 1
    conv, schema, max_tokens = llm.calls[0]
    assert schema is None and max_tokens == 300
    assert conv[1]["content"].startswith("Company: DAL\nQuestion: How exposed")
    assert "[5] FY2023. Fuel." in rec["inputs"] and "[6]" not in rec["inputs"]


def test_two_companies_get_one_call_each_and_one_embedding():
    tools = FakeTools()
    llm = FakeLlm([("DAL text.", None), ("UAL text.", None)])
    rec = asyncio.run(before_one(tools, llm, question(tickers=("DAL", "UAL"))))
    assert rec["answer"] == "DAL: DAL text.\n\nUAL: UAL text."
    assert rec["gemini_calls"] == 2 and len(tools.embedder.seen) == 1
    assert "Company: DAL" in rec["inputs"] and "Company: UAL" in rec["inputs"]


def test_errors_and_missing_excerpts_mark_the_question():
    rec = asyncio.run(before_one(FakeTools(), FakeLlm([("", "HTTP 503: busy")]), question()))
    assert rec["status"] == "error" and rec["errors"] == ["DAL: HTTP 503: busy"]
    rec = asyncio.run(before_one(FakeTools(empty={27904}), FakeLlm([]), question()))
    assert rec["errors"] == ["DAL: no excerpts"] and rec["gemini_calls"] == 0


def test_run_before_resumes_caps_calls_and_never_saves_a_quota_error(tmp_path):
    out = tmp_path / "before.jsonl"
    qs = [question("q1"), question("q2", ("DAL", "UAL")), question("q3")]
    llm = FakeLlm([("one", None)])
    run = asyncio.run(run_before(qs, FakeTools(), llm, out, max_calls=2))
    assert run["stopped"] == "call cap 2 reached before q2"  # q2 needs 2 more calls
    assert [r["qid"] for r in map(json.loads, out.read_text().splitlines())] == ["q1"]

    llm = FakeLlm([("a", None), ("", "quota: 500 / 500 requests already sent")])
    run = asyncio.run(run_before(qs, FakeTools(), llm, out, max_calls=10))
    assert run["already_done"] == 1 and run["answered_now"] == 0
    assert run["stopped"] == "daily quota reached at q2 (not written)"
    assert len(out.read_text().splitlines()) == 1  # q2 will be asked again after the reset


def test_valid_years_and_financials_skip_years_the_tool_rejects():
    assert valid_years([2025, 2010, 2023, 2023]) == [2023, 2025]
    tools = FakeTools()
    assert financials(tools, question(tickers=("DAL", "UAL"), years=(2023, 2030))) != []
    assert tools.financials_calls == [("DAL", [2023]), ("UAL", [2023])]
    assert financials(FakeTools(), question(years=(2010,))) == []


def crew_rec(status, answer, draft, excerpts, lines):
    return {"qid": "dev-001", "status": status, "answer": answer, "last_draft": draft,
            "excerpts": excerpts, "figure_lines": lines}  # fmt: skip


def test_crew_texts_delivered_only_when_answered():
    rec = crew_rec("blocked", None, "Revenue was $9 billion.", "[1] text", ["[F1] DAL ..."])
    t = crew_texts(rec)
    assert t["delivered"] is None and t["last_draft"] == "Revenue was $9 billion."
    assert "[1] text" in t["inputs"] and "[F1] DAL" in t["inputs"]


def test_score_and_summarize_three_systems():
    q = question()
    before = {"status": "answered", "answer": "Fuel rose 10% and $3.4 billion [1].",
              "inputs": INPUTS}  # fmt: skip
    good = "Revenue was $58.05 billion [F1]."
    rows = [
        score_question(q, ALLOWED, before, crew_rec("answered", good, good, INPUTS, [])),
        score_question(
            q, ALLOWED, None, crew_rec("blocked", None, "Revenue was $9 billion.", INPUTS, [])
        ),
    ]
    assert rows[1]["before"] is None and rows[1]["after_delivered"] is None
    s = summarize(rows)
    assert (s["before"]["answers_scored"], s["before"]["figures"]) == (1, 2)
    assert (s["before"]["in_excerpts"], s["before"]["unsupported"]) == (1, 1)
    assert s["before"]["failing_share"] == 1.0 and s["before"]["answers_not_scored"] == 1
    assert s["after_delivered"]["failing"] == 0 and s["after_delivered"]["matched"] == 1
    assert s["after_last_draft"]["unsupported_share"] == 0.5  # $9 billion of 2 figures
    assert s["after_withheld"] == {"blocked": 1, "error": 0, "questions": 2}
    assert s["after_last_draft"]["answers_with_unsupported"] == 1
    assert s["after_last_draft"]["answers_with_unsupported_ci95"] == [0.0945, 0.9055]  # 1 of 2
    assert s["after_delivered"]["answers_with_unsupported_ci95"] == [0.0, 0.7935]  # 0 of 1


def test_r1_judges_both_systems_with_one_rubric_call():
    seen = []

    def fake_r1(q, rec):
        seen.append(rec)
        return ("$58" in (rec.get("answer") or ""), [])

    q = question()
    before = {"status": "answered", "answer": "The excerpts don't give revenue [1].", "inputs": ""}
    crew = crew_rec("answered", "Revenue was $58.05 billion [F1].", "", INPUTS, [])
    row = add_r1({"answerable": True}, q, before, crew, check=fake_r1)
    assert (row["before_r1"], row["after_r1"]) == (False, True)
    assert seen[0] == {"status": "answered", "answer": before["answer"]}  # the crew's shape
    assert add_r1({"answerable": True}, q, None, None, check=fake_r1)["before_r1"] is None

    rows = [
        {**score_question(q, ALLOWED, before, crew), "before_r1": False, "after_r1": True},
        {**score_question(q | {"answerable": False}, ALLOWED, before, crew),
         "before_r1": True, "after_r1": True},
    ]  # fmt: skip
    s = summarize(rows)
    r = s["r1_asked_figures_stated"]
    assert r["before"]["all"] == {"pass": 1, "of": 2, "ci95": r["before"]["all"]["ci95"]}
    assert r["before"]["answerable"]["pass"] == 0 and r["before"]["answerable"]["of"] == 1
    assert r["after"]["all"]["pass"] == 2
    assert (
        s["before"]["answers_with_figures"] == 0
        and s["after_delivered"]["answers_with_figures"] == 2
    )
