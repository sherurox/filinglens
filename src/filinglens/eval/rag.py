"""RAGAS evaluation of the FL-M6 crew's answers with a local judge (FL-M7 T8, decision M7-2).

    uv run python -m filinglens.eval.rag samples --split dev
    uv run --group api --group eval python -m filinglens.eval.rag run --split dev --mode record
    uv run --group eval python -m filinglens.eval.rag run --split dev --mode replay

Set: the FL-M6 analyst questions with the crew's existing answers (no new answers). A sample is
the question as the crew got it, the answer as delivered (citations kept), and as contexts every
numbered excerpt the writer saw plus one block with the figure lines it was given. Blocked or
failed answers are not scored; they are counted. Samples go to eval_cache/<split>/samples.jsonl,
committed, so the CI replay never needs the git-ignored data/interim.

Metrics (ragas 0.4.4, `ragas.metrics.collections`): Faithfulness, AnswerRelevancy and
ContextPrecisionWithoutReference (the excerpts have no chunk-level gold). Judge: Qwen3-4B-AWQ on
the local vLLM server, thinking off, seed 0, JSON-schema structured output. AnswerRelevancy runs
with strictness 1, not RAGAS's default 3: with the fixed seed the repeated generations are
identical (dev smoke run: 2 distinct vectors for question + 3 generations), so 3 only costs
calls. AnswerRelevancy's embeddings are bge-base-en-v1.5 (the project's int8 ONNX encoder, no
query instruction: both sides are questions). Every judge reply and every vector goes through
eval/judge_cache.py, so the CI replay recomputes the same scores with no model; a replay with any
cache miss is invalid.

Summary per metric: answers scored, answers whose score failed (judge error or NaN), mean and a
95% bootstrap interval over answers (10,000 resamples, seed 0), for all scored answers and for the
answerable ones.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from filinglens.eval.judge_cache import CachingTransport, JudgeCache, VectorCache

ANSWERS = {
    "dev": Path("data/interim/agents/answers_dev_dev3.jsonl"),
    "test": Path("data/interim/agents/answers_test_test.jsonl"),
}
CACHE_DIR = Path("eval_cache")
RULE = Path("bench/m7_eval_rule.json")
ONNX_DIR = Path("data/interim/serve/onnx")
ONNX_MODEL = ONNX_DIR / "bge-base.eager-opt-int8.onnx"
ONNX_TOKENIZER = ONNX_DIR / "bge-base.tokenizer.json"

JUDGE_URL = "http://127.0.0.1:58000/v1"
JUDGE_MODEL = "qwen3-4b-awq"  # served name = build folder (a link to the pinned HF snapshot)
JUDGE_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}, "seed": 0}
JUDGE_MAX_TOKENS = 2048
CONCURRENCY = 4  # = the server's --max-num-seqs
STRICTNESS = 1  # AnswerRelevancy generations (see the docstring)
METRICS = ("faithfulness", "answer_relevancy", "context_precision")
N_BOOT = 10_000

EXCERPT_START = re.compile(r"\n\s*\n(?=\[\d+\] )")


# ---------------------------------------------------------------- samples


def split_excerpts(text: str) -> list[str]:
    """The writer's numbered excerpts ('[1] DAL 10-K, ...' blocks) as separate contexts."""
    return [p.strip() for p in EXCERPT_START.split(text.strip()) if p.strip()]


def contexts(rec: dict) -> list[str]:
    parts = split_excerpts(rec.get("excerpts") or "")
    lines = rec.get("figure_lines") or []
    if lines:
        parts.append("\n".join(lines))
    return parts


def build_samples(questions: list[dict], answers: list[dict]) -> tuple[list[dict], dict]:
    """One sample per delivered answer, in question order; the rest counted by status."""
    by_qid = {a["qid"]: a for a in answers}
    samples, skipped = [], {}
    for q in questions:
        rec = by_qid.get(q["qid"])
        status = rec["status"] if rec else "missing"
        if status != "answered" or not rec.get("answer"):
            skipped[status] = skipped.get(status, 0) + 1
            continue
        samples.append(
            {
                "qid": q["qid"],
                "template": q["template"],
                "answerable": q["answerable"],
                "user_input": q["question"],
                "response": rec["answer"],
                "retrieved_contexts": contexts(rec),
            }
        )
    return samples, skipped


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- summary


def bootstrap_ci(values: list[float], n_boot: int = N_BOOT, seed: int = 0) -> list[float] | None:
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def metric_summary(rows: list[dict], metric: str) -> dict:
    values = [r["scores"][metric] for r in rows if r["scores"].get(metric) is not None]
    return {
        "scored": len(values),
        "failed": sum(1 for r in rows if r["scores"].get(metric) is None),
        "mean": round(float(np.mean(values)), 4) if values else None,
        "ci95": bootstrap_ci(values),
    }


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    return {
        m: {"all": metric_summary(rows, m), "answerable": metric_summary(answerable, m)}
        for m in METRICS
    }


# ---------------------------------------------------------------- judge, embeddings, metrics


def make_embeddings(cache: VectorCache):
    """A ragas embedding whose vectors all come through the VectorCache."""
    from ragas.embeddings import BaseRagasEmbedding

    class CachedEmbedding(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs) -> list[float]:
            return cache.vectors([text])[0]

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return cache.vectors([text])[0]

        def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return cache.vectors(list(texts))

        async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return cache.vectors(list(texts))

    return CachedEmbedding()


def onnx_embed():
    from filinglens.api.embedder import OnnxEmbedder

    encoder = OnnxEmbedder(ONNX_MODEL, ONNX_TOKENIZER, threads=4)
    return lambda texts: encoder.embed_texts(texts).tolist()


def make_llm(transport: CachingTransport, replay: bool, mode: str):
    import httpx
    import instructor
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    client = AsyncOpenAI(
        base_url=JUDGE_URL,
        api_key="unused",
        max_retries=0 if replay else 2,
        timeout=600,
        http_client=httpx.AsyncClient(transport=transport, timeout=600),
    )
    modes = {"json_schema": instructor.Mode.JSON_SCHEMA, "json": instructor.Mode.JSON}
    mode_ = modes[mode]
    return llm_factory(
        JUDGE_MODEL, provider="openai", client=client, mode=mode_, max_tokens=JUDGE_MAX_TOKENS
    )


def make_metrics(llm, embeddings) -> dict:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithoutReference,
        Faithfulness,
    )

    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=STRICTNESS),
        "context_precision": ContextPrecisionWithoutReference(llm=llm),
    }


def metric_args(name: str, s: dict) -> dict:
    args = {"user_input": s["user_input"], "response": s["response"]}
    if name != "answer_relevancy":
        args["retrieved_contexts"] = s["retrieved_contexts"]
    return args


def as_score(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, 6)


async def score_one(metrics: dict, s: dict) -> dict:
    scores, errors = {}, {}
    for name, metric in metrics.items():  # one metric at a time per answer
        try:
            result = await metric.ascore(**metric_args(name, s))
            scores[name] = as_score(result.value)
            if scores[name] is None:
                errors[name] = f"not a number: {result.value!r}"
        except Exception as e:  # recorded per answer; the summary counts it as failed
            scores[name] = None
            errors[name] = f"{type(e).__name__}: {str(e)[:300]}"
    row = {"qid": s["qid"], "template": s["template"], "answerable": s["answerable"]}
    return row | {"scores": scores, "errors": errors}


async def score_all(metrics: dict, samples: list[dict]) -> list[dict]:
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(s: dict) -> dict:
        async with gate:
            row = await score_one(metrics, s)
            print(f"{s['qid']} {row['scores']}", flush=True)
            return row

    return list(await asyncio.gather(*(one(s) for s in samples)))


# ---------------------------------------------------------------- commands


def split_dir(split: str) -> Path:
    return CACHE_DIR / split


def cmd_samples(args: argparse.Namespace) -> dict:
    from filinglens.agents.questions import load_questions

    questions = load_questions(args.split, allow_test=args.allow_test)
    answers = read_jsonl(ANSWERS[args.split])
    samples, skipped = build_samples(questions, answers)
    out = split_dir(args.split) / "samples.jsonl"
    write_jsonl(out, samples)
    n_ctx = [len(s["retrieved_contexts"]) for s in samples]
    ctx = {"min": min(n_ctx), "max": max(n_ctx), "total": sum(n_ctx)} if n_ctx else None
    return {
        "answers": str(ANSWERS[args.split]),
        "samples": str(out),
        "questions": len(questions),
        "scored_answers": len(samples),
        "not_scored": skipped,
        "contexts_per_answer": ctx,
    }


def cmd_run(args: argparse.Namespace) -> dict:
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test split: pass --allow-test")
    if args.split == "test" and args.mode == "record" and not RULE.is_file():
        raise SystemExit(f"commit the rule {RULE} before judging the test split")
    replay = args.mode == "replay"
    d = split_dir(args.split)
    samples = read_jsonl(d / "samples.jsonl")
    if args.limit:
        samples = samples[: args.limit]
    judge = JudgeCache(d / "judge.jsonl", args.mode)
    vectors = VectorCache(d / "vectors.jsonl", args.mode, None if replay else onnx_embed())
    transport = CachingTransport(judge, extra_body=JUDGE_EXTRA)
    llm = make_llm(transport, replay, args.structured)
    metrics = make_metrics(llm, make_embeddings(vectors))
    rows = asyncio.run(score_all(metrics, samples))
    if not replay:  # a full run keeps only what it served; a --limit smoke run keeps everything
        judge.compact(prune=not args.limit)
        vectors.compact(prune=not args.limit)
    body = {
        "mode": args.mode,
        "judge": {
            "url": JUDGE_URL,
            "model": JUDGE_MODEL,
            "extra_body": JUDGE_EXTRA,
            "max_tokens": JUDGE_MAX_TOKENS,
            "structured_output": args.structured,
            "answer_relevancy_strictness": STRICTNESS,
        },
        "samples": len(samples),
        "summary": summarize(rows),
        "cache": {"judge": dict(judge.stats), "vectors": dict(vectors.stats)},
        "rows": rows,
    }
    if replay:
        body["valid_replay"] = judge.stats["misses"] == 0 and vectors.stats["misses"] == 0
        recorded = Path(f"bench/eval_{args.split}.json")
        if recorded.is_file():
            body["same_as_recorded"] = json.loads(recorded.read_text())["rows"] == rows
    return body


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("samples", help="crew answers -> eval_cache/<split>/samples.jsonl")
    s.add_argument("--split", choices=["dev", "test"], required=True)
    s.add_argument("--allow-test", action="store_true")
    r = sub.add_parser("run", help="score the samples (record: judge on; replay: cache only)")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--allow-test", action="store_true")
    r.add_argument("--mode", choices=["record", "replay"], required=True)
    r.add_argument("--structured", choices=["json_schema", "json"], default="json_schema")
    r.add_argument("--limit", type=int, default=None, help="first N samples (smoke test)")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    body = cmd_samples(args) if args.command == "samples" else cmd_run(args)
    record = {
        "command": " ".join(["python -m filinglens.eval.rag", *argv]),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    if args.command == "run" and not args.limit:
        suffix = "_replay" if args.mode == "replay" else ""
        out = Path(f"bench/eval_{args.split}{suffix}.json")
        out.write_text(json.dumps(record, indent=2) + "\n")
    shown = {k: v for k, v in record.items() if k != "rows"}
    print(json.dumps(shown, indent=2))


if __name__ == "__main__":
    main()
