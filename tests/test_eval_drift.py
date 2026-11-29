"""Drift inputs: panel, sample, text features, the served student's log-probabilities (FL-M7 T5).

A tiny regex tokenizer stands in for Qwen's and a fake server for vLLM, so these run without a GPU.
"""

import asyncio
import json
import re

import pytest

from filinglens.eval import drift
from filinglens.eval.drift import (
    draw,
    drift_rows,
    eligible,
    extract_one,
    panel,
    parse_choice,
    request_body,
    run_extract,
    text_features,
    token_id,
)

WORDS = " ".join(["word"] * 45)


def para(cik, year, i, text=WORDS, n_words=45):
    return {"para_id": f"{cik}-{year}:{i}", "cik": cik, "period_year": year, "sector": "retail",
            "ticker": f"T{cik}", "heading": "H", "text": text, "n_words": n_words}  # fmt: skip


def test_eligible_needs_40_words_and_no_bullet():
    assert eligible(para(1, 2019, 0))
    assert not eligible(para(1, 2019, 0, n_words=39))
    assert not eligible(para(1, 2019, 0, text="• " + WORDS))


def test_panel_needs_both_years_and_draw_is_seeded_per_cell():
    rows = [para(1, 2019, i) for i in range(6)] + [para(1, 2025, i) for i in range(2)]
    rows += [para(2, 2019, 0)]  # no 2025 paragraph: not in the panel
    rows += [para(3, 2019, 0), para(3, 2025, 0, n_words=10)]  # 2025 not eligible
    rows += [para(1, 2022, 0)]  # another year: ignored
    assert panel(rows) == [1]
    picked = draw(rows, [1], k=4, seed=5)
    assert [p["period_year"] for p in picked] == [2019] * 4 + [2025] * 2  # k cap; all of 2025
    assert picked == draw(list(reversed(rows)), [1], k=4, seed=5)  # input order doesn't matter
    assert {p["para_id"] for p in picked} != {p["para_id"] for p in draw(rows, [1], 4, seed=6)}
    # a cell's draw doesn't depend on other cells
    more = rows + [para(4, 2019, 0), para(4, 2025, 0)]
    assert [p for p in draw(more, [1, 4], 4, 5) if p["cik"] == 1] == picked


def test_text_features_digits_and_themes():
    f = text_features("Inflation rose 5% in 2022 while COVID-19 hit our supply chain.")
    assert f["n_words"] == 11 and f["digit_word_share"] == pytest.approx(3 / 11, abs=1e-4)
    assert f["theme_inflation"] == f["theme_pandemic"] == f["theme_supply_chain"] == 1
    assert f["theme_climate"] == 0 and f["theme_artificial_intelligence"] == 0
    assert text_features("")["digit_word_share"] == 0.0
    assert text_features("We use AI tools.")["theme_artificial_intelligence"] == 1
    assert text_features("We maintain our goals.")["theme_artificial_intelligence"] == 0


def test_request_body_asks_for_token_ids_and_top_20():
    body = request_body([{"role": "user", "content": "x"}])
    assert body["model"] == "gptq-w4a16" and body["temperature"] == 0.0
    assert body["logprobs"] is True and body["top_logprobs"] == 20
    assert body["return_tokens_as_token_ids"] is True
    assert body["response_format"]["type"] == "json_schema"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_token_id():
    assert token_id("token_id:151645") == 151645
    with pytest.raises(ValueError, match="return_tokens_as_token_ids"):
        token_id("macro")


class FakeTokenizer:
    """Words, underscores and single characters are tokens (as tests/test_kaggle_teacher.py)."""

    def __init__(self) -> None:
        self.pattern = re.compile(r"[A-Za-z]+|\d+|\s+|.")
        self.vocab: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        return [self.vocab.setdefault(t, len(self.vocab)) for t in self.pattern.findall(text)]

    def decode(self, ids: list[int]) -> str:
        inverse = {v: k for k, v in self.vocab.items()}
        return "".join(inverse[i] for i in ids)


ANSWER = {"rationale": "Prices.", "category": "macro_market", "severity": 2,
          "first_seen_year": 2019, "unsure": False}  # fmt: skip


def server_reply(tok: FakeTokenizer, answer: dict = ANSWER) -> dict:
    """A vLLM chat completion with logprobs as token ids; at the category step, macro_market
    gets most of the mass and competition_demand some."""
    raw = json.dumps(answer, separators=(",", ":"))
    ids = tok.encode(raw)
    macro, competition = tok.encode("macro")[0], tok.encode("competition")[0]
    steps = []
    for i in ids:
        top = [{"token": f"token_id:{i}", "logprob": -0.01}]
        if i == macro:
            top = [{"token": f"token_id:{macro}", "logprob": -0.1},
                   {"token": f"token_id:{competition}", "logprob": -2.5}]  # fmt: skip
        steps.append({"token": f"token_id:{i}", "logprob": -0.01, "top_logprobs": top})
    return {
        "choices": [{"message": {"content": raw}, "finish_reason": "stop",
                     "logprobs": {"content": steps}}],
        "usage": {"completion_tokens": len(ids)},
    }  # fmt: skip


TASK = {
    "task_no": 1,
    "para_id": "p1",
    "cik": 1,
    "ticker": "T1",
    "sector": "retail",
    "period_year": 2025,
    "heading": "H",
    "text": WORDS,
    "first_seen": {"suggested": 2025, "candidates": []},
}


def test_parse_choice_reads_ids_and_top_logprobs():
    tok = FakeTokenizer()
    text, ids, tops, finish = parse_choice(server_reply(tok))
    assert json.loads(text) == ANSWER and finish == "stop"
    assert tok.decode(ids) == text and len(tops) == len(ids)
    assert all(isinstance(k, int) for t in tops for k in t)


def test_extract_one_gives_category_and_confidence():
    tok = FakeTokenizer()
    sent = []

    async def post(body):
        sent.append(body)
        return 200, server_reply(tok)

    rec = asyncio.run(extract_one(TASK, post, tok.decode, tok.encode, "rules"))
    assert rec["error"] is None and rec["valid"] is True and rec["category"] == "macro_market"
    assert rec["first_token_consistent"] is True
    assert rec["chosen_confidence"] == pytest.approx(0.9168, abs=1e-4)  # e^-0.1 / (e^-0.1 + e^-2.5)
    assert rec["period_year"] == 2025 and "task" not in rec and "raw" not in rec
    assert sent[0]["messages"][0] == {"role": "system", "content": "rules"}


def test_extract_one_records_http_and_transport_errors():
    tok = FakeTokenizer()

    async def http_500(body):
        return 500, {"error": "boom"}

    async def broken(body):
        raise ConnectionError("down")

    rec = asyncio.run(extract_one(TASK, http_500, tok.decode, tok.encode, "rules"))
    assert rec["error"].startswith("HTTP 500")
    rec = asyncio.run(extract_one(TASK, broken, tok.decode, tok.encode, "rules"))
    assert rec["error"] == "transport: ConnectionError"


def test_run_extract_resumes_and_retries_only_failures(tmp_path):
    tok = FakeTokenizer()
    out = tmp_path / "extract.jsonl"
    tasks = [TASK | {"task_no": i + 1, "para_id": f"p{i}"} for i in range(3)]
    calls = []

    async def flaky(body):
        calls.append(body)
        return (500, {}) if len(calls) == 2 else (200, server_reply(tok))

    first = asyncio.run(run_extract(tasks, flaky, tok.decode, tok.encode, "r", out, concurrency=1))
    assert (first["sent"], first["ok"], first["error"]) == (3, 2, 1)
    again = asyncio.run(run_extract(tasks, flaky, tok.decode, tok.encode, "r", out, concurrency=1))
    assert (again["already_done"], again["sent"], again["ok"]) == (2, 1, 1)  # only the failure


def test_drift_rows_join_features_and_mark_invalid_and_missing():
    sample = [TASK | {"para_id": f"p{i}", "text": "Inflation is up 5%."} for i in range(3)]
    records = [
        {"para_id": "p0", "valid": True, "category": "macro_market", "chosen_confidence": 0.9,
         "error": None},
        {"para_id": "p1", "valid": False, "category": "people", "chosen_confidence": None,
         "error": None},
        {"para_id": "p2", "error": "HTTP 500: x"},
    ]  # fmt: skip
    rows = drift_rows(sample, records)
    assert [r["category"] for r in rows] == ["macro_market", "invalid", "missing"]
    assert rows[0]["chosen_confidence"] == 0.9 and rows[0]["theme_inflation"] == 1
    assert rows[0]["n_words"] == 4 and rows[2]["valid"] is False


def test_years_are_the_spec_years():
    assert drift.YEARS == (2019, 2025)
