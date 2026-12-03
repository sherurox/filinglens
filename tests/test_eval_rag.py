"""RAGAS sample building, summary and the cached embedding (FL-M7 T8). No judge, no model."""

from __future__ import annotations

import asyncio
import math

import pytest

from filinglens.eval import rag
from filinglens.eval.judge_cache import VectorCache

EXCERPTS = (
    "[1] DAL 10-K, fiscal year ended in 2023. Fuel. Jet fuel prices may rise.\n\n"
    "[2] DAL 10-K, fiscal year ended in 2020, 2024 (near-identical text in each). Labor. "
    "Pilots may strike.\n\n[3] UAL 10-K, fiscal year ended in 2024. Weather.\nStorms disrupt [1] "
    "schedules."
)


def test_split_excerpts_keeps_each_numbered_block_whole():
    parts = rag.split_excerpts(EXCERPTS)
    assert [p[:4] for p in parts] == ["[1] ", "[2] ", "[3] "]
    assert parts[2].endswith("Storms disrupt [1] schedules.")  # a citation inside is not a cut
    assert rag.split_excerpts("") == []


def test_contexts_are_the_excerpts_plus_one_figure_block():
    rec = {"excerpts": EXCERPTS, "figure_lines": ["[F1] DAL revenue 2023: $58.0B", "[F2] x"]}
    ctx = rag.contexts(rec)
    assert len(ctx) == 4 and ctx[3] == "[F1] DAL revenue 2023: $58.0B\n[F2] x"
    assert rag.contexts({"excerpts": None, "figure_lines": []}) == []


def q(qid, answerable=True):
    return {"qid": qid, "template": "t", "answerable": answerable, "question": f"Q {qid}?"}


def a(qid, status="answered", answer="A [1]."):
    return {
        "qid": qid,
        "status": status,
        "answer": answer if status == "answered" else None,
        "excerpts": EXCERPTS,
        "figure_lines": [],
    }


def test_build_samples_scores_delivered_answers_and_counts_the_rest():
    questions = [q("d1"), q("d2"), q("d3", answerable=False), q("d4")]
    answers = [a("d1"), a("d2", status="blocked"), a("d3", answer="Not in the filings [1].")]
    samples, skipped = rag.build_samples(questions, answers)
    assert [s["qid"] for s in samples] == ["d1", "d3"]
    assert skipped == {"blocked": 1, "missing": 1}
    s = samples[0]
    assert s["user_input"] == "Q d1?" and s["response"] == "A [1]."
    assert len(s["retrieved_contexts"]) == 3 and samples[1]["answerable"] is False


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    values = [0.2, 0.9, 1.0, 0.5, 0.75, 0.0, 1.0]
    lo, hi = rag.bootstrap_ci(values, n_boot=2000)
    assert lo <= sum(values) / len(values) <= hi
    assert rag.bootstrap_ci(values, n_boot=2000) == [lo, hi]
    assert rag.bootstrap_ci([]) is None
    assert rag.bootstrap_ci([0.5, 0.5]) == [0.5, 0.5]


def row(qid, answerable, **scores):
    return {"qid": qid, "answerable": answerable, "scores": scores}


def test_summary_counts_failures_and_splits_answerable():
    rows = [
        row("a", True, faithfulness=1.0, answer_relevancy=0.8, context_precision=None),
        row("b", True, faithfulness=0.5, answer_relevancy=0.6, context_precision=0.4),
        row("c", False, faithfulness=0.0, answer_relevancy=None, context_precision=0.2),
    ]
    out = rag.summarize(rows)
    f = out["faithfulness"]
    assert f["all"]["scored"] == 3 and f["all"]["failed"] == 0 and f["all"]["mean"] == 0.5
    assert f["answerable"]["mean"] == 0.75 and f["answerable"]["scored"] == 2
    assert out["answer_relevancy"]["all"]["failed"] == 1
    expected = {"scored": 1, "failed": 1, "mean": 0.4, "ci95": [0.4, 0.4]}
    assert out["context_precision"]["answerable"] == expected


def test_as_score_rejects_nan_and_non_numbers():
    assert rag.as_score(0.123456789) == 0.123457
    assert rag.as_score(math.nan) is None and rag.as_score("x") is None
    assert rag.as_score(None) is None


def test_metric_args_match_each_metric():
    s = {"user_input": "Q?", "response": "A.", "retrieved_contexts": ["c"]}
    full = {"user_input", "response", "retrieved_contexts"}
    assert set(rag.metric_args("faithfulness", s)) == full
    assert set(rag.metric_args("answer_relevancy", s)) == {"user_input", "response"}
    assert "retrieved_contexts" in rag.metric_args("context_precision", s)


def test_test_split_needs_the_flag_and_the_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "RULE", tmp_path / "missing_rule.json")
    base = ["run", "--split", "test", "--mode", "record"]
    with pytest.raises(SystemExit, match="allow-test"):
        rag.cmd_run(rag_args(base))
    with pytest.raises(SystemExit, match="rule"):
        rag.cmd_run(rag_args([*base, "--allow-test"]))


def rag_args(argv):
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("command")
    p.add_argument("--split")
    p.add_argument("--mode")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--structured", default="json_schema")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def test_cached_embedding_serves_vectors_through_the_cache(tmp_path):
    pytest.importorskip("ragas")
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return [[1.0, 0.0] if "risk" in t else [0.0, 1.0] for t in texts]

    emb = rag.make_embeddings(VectorCache(tmp_path / "v.jsonl", "record", embed))
    assert emb.embed_text("what risk?") == [1.0, 0.0]
    assert asyncio.run(emb.aembed_texts(["what risk?", "other"])) == [[1.0, 0.0], [0.0, 1.0]]
    assert calls == [["what risk?"], ["other"]]
    replay = rag.make_embeddings(VectorCache(tmp_path / "v.jsonl", "replay", None))
    assert asyncio.run(replay.aembed_text("other")) == [0.0, 1.0]
