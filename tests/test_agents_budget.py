import asyncio
import json

import pytest

pytest.importorskip("numpy")

from filinglens.agents import budget as b  # noqa: E402
from filinglens.agents.context import build_context  # noqa: E402
from filinglens.serve.backends import Reply  # noqa: E402


def words(texts):
    return [len(t.split()) for t in texts]


def hit(cid, year, text, score, ticker="AEP"):
    return {
        "rank": 1,
        "chunk_id": cid,
        "fiscal_year": year,
        "filing_url": f"https://www.sec.gov/Archives/edgar/data/4904/{year}/",
        "heading": None,
        "text": text,
        "dense_score": score,
        "rerank_score": score,
        "ticker": ticker,
    }


HITS = [
    hit(
        "a#0", 2024, "Wildfires could damage our transmission lines and cause large liabilities.", 9
    ),
    hit(
        "b#0", 2023, "Wildfires could damage our transmission lines and cause large liabilities.", 8
    ),
    hit("c#0", 2024, "Interest rates may raise our cost of capital for new generation plants.", 7),
    hit(
        "d#0", 2024, "Cyber attacks on grid control systems could disrupt service to customers.", 6
    ),
]


def test_rpm_keeps_large_budgets_under_the_token_limit():
    assert b.rpm_for(2048) == b.rpm_for(8192) == b.MAX_RPM
    assert b.rpm_for(16384) == 9
    for budget in b.BUDGETS:
        per_call = b.GEMINI_PER_STUDENT * budget + b.PROMPT_OVERHEAD
        assert b.rpm_for(budget) * per_call <= b.TPM_TARGET


def test_sample_is_fixed_and_independent_of_input_order():
    qs = [{"query_id": f"q{i}"} for i in range(200)]
    s1 = b.sample(qs)
    s2 = b.sample(list(reversed(qs)))
    assert s1 == s2 and len(s1) == b.SAMPLE
    assert len({q["query_id"] for q in s1}) == b.SAMPLE


def test_evidence_counts_a_folded_near_copy():
    ctx = build_context(HITS, 10_000, words)
    assert ctx.stats["near_copies_folded"] == 1
    got = b.evidence(ctx, {"b#0": 2, "zzz": 1})  # the grade-2 chunk was folded under a#0
    assert got == {"grade2": True, "grade2_only_in_cut_excerpt": False, "graded": True}
    assert b.evidence(ctx, {"zzz": 2}) == {
        "grade2": False,
        "grade2_only_in_cut_excerpt": False,
        "graded": False,
    }


def test_evidence_flags_a_chunk_seen_only_in_a_cut_excerpt():
    long = " ".join(f"Sentence {i} about storm damage to our poles and lines." for i in range(12))
    hits = [*HITS, hit("e#0", 2024, long, 5)]  # same year: last in the order
    full = build_context(hits, 10_000, words).excerpts
    room = sum(e.tokens for e in full[:-1]) + 45  # the last excerpt gets 45 tokens: it is cut
    ctx = build_context(hits, room, words)
    assert ctx.excerpts[-1].truncated and ctx.excerpts[-1].chunk_ids == ["e#0"]
    got = b.evidence(ctx, {"e#0": 2})
    assert got["grade2"] and got["grade2_only_in_cut_excerpt"]
    assert not b.evidence(ctx, {"e#0": 2, "a#0": 2})["grade2_only_in_cut_excerpt"]


def test_conversation_carries_excerpts_and_question():
    ctx = build_context(HITS, 10_000, words)
    q = {"ticker": "AEP", "period_year": 2024, "question": "What could wildfires cause for AEP?"}
    conv = b.conversation(q, ctx, "SYSTEM")
    assert conv[0] == {"role": "system", "content": "SYSTEM"}
    user = conv[1]["content"]
    assert "FY2024" in user and "[1] AEP 10-K" in user and user.endswith(q["question"])


def test_choose_takes_the_smallest_budget_not_detectably_worse():
    best = [0.6, 0.7, 0.5, 0.8] * 20
    same = [x + (0.1 if i % 4 == 1 else -0.11 if i % 4 == 3 else 0) for i, x in enumerate(best)]
    worse = [x - 0.3 for x in best]
    chosen, top, cis = b.choose({2048: worse, 4096: same, 8192: best, 16384: best})
    assert top == 8192  # tie with 16384 goes to the smaller budget
    assert chosen == 4096
    assert cis[2048][1] < 0


def test_paired_ci_is_deterministic():
    a, c = [0.1 * i for i in range(30)], [0.1 * i + 0.05 for i in range(30)]
    assert b.paired_ci(a, c) == b.paired_ci(a, c) == [-0.05, -0.05]


def reply(text="Wildfires could cause large liabilities.", error=None):
    return Reply("gemini", "m", text, 500, 10, 0, 1.0, "stop", error)


def run_answers(tmp_path, chat_replies, max_calls, budgets=(2048, 4096)):
    items = [
        {
            "query_id": f"q{i}",
            "ticker": "AEP",
            "period_year": 2024,
            "question": "What could wildfires cause?",
            "reference": "Wildfires could cause large liabilities for AEP.",
        }
        for i in range(3)
    ]
    hits = {q["query_id"]: HITS for q in items}
    rpms, closed = [], []
    replies = iter(chat_replies)

    def make_chat(rpm):
        rpms.append(rpm)

        async def chat(conv, schema, max_tokens):
            assert schema is None and max_tokens == b.QA_MAX_TOKENS
            return next(replies)

        async def close():
            closed.append(rpm)

        return chat, close

    out = tmp_path / "answers.jsonl"
    coro = b.answer_all(items, hits, words, "S", make_chat, max_calls, out, budgets)
    result = asyncio.run(coro)
    return result, out, rpms, closed


def test_answer_all_writes_scores_resumes_and_respects_the_cap(tmp_path):
    result, out, rpms, closed = run_answers(tmp_path, [reply()] * 4, max_calls=4)
    assert result["calls"] == 4 and result["stopped"].startswith("--max-gemini-calls")
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["query_id"], r["budget"]) for r in rows][-1] == ("q0", 4096)
    assert rows[0]["token_f1"] > 0.5 and rows[0]["error"] is None
    assert len(closed) == len(rpms) == 2  # every backend closed

    result, out, _, _ = run_answers(tmp_path, [reply()] * 10, max_calls=10)  # resume
    assert result["calls"] == 2 and result["stopped"] is None and result["pairs_done"] == 6


def test_answer_all_scores_failures_zero_and_stops_on_quota(tmp_path):
    seq = [reply(error="http 503"), reply(error="quota: 500 / 500 requests already sent")]
    result, out, _, closed = run_answers(tmp_path, seq, max_calls=10)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["token_f1"] == 0.0 and rows[0]["error"] == "http 503"
    assert result["stopped"].startswith("quota:") and closed  # the quota pair is still to do
    assert b.done_pairs(out) == {("q0", 2048)}


def test_report_refuses_until_every_pair_is_answered():
    items = [{"query_id": "q0"}]
    with pytest.raises(SystemExit, match="not answered yet"):
        b.report_rows([], {"all": {}, "sample": {}}, items)


def test_selection_rule_is_written_down():
    assert "smallest budget" in b.SELECTION_RULE and "includes 0" in b.SELECTION_RULE
