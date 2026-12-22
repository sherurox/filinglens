"""RAGAS evaluation of the FL-M6 crew's answers with a local judge (FL-M7 T8, decision M7-2).

    uv run python -m filinglens.eval.rag samples --split dev
    uv run --group api --group eval python -m filinglens.eval.rag run --split dev --mode record
    uv run --group eval python -m filinglens.eval.rag run --split dev --mode replay
    uv run --group eval python -m filinglens.eval.rag baseline     # T9, from bench/eval_test.json
    uv run --group eval python -m filinglens.eval.rag gate         # T9, the CI gate (exit 1 = fail)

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

CI gate (T9, bench/m7_eval_rule.json): `baseline` stores the test run's faithfulness (exact mean
over scored answers, scored and failed counts); `gate` replays faithfulness only from the committed
cache, with no model, and exits 1 if the mean is more than MAX_DROP below the baseline, if any
cache entry is missing, or if fewer answers are scored or more fail than in the baseline.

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
BASELINE = Path("bench/eval_baseline.json")
MAX_DROP = 0.03  # faithfulness, 0-1 scale: "more than 3 points" (spec, D1)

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
    samples: list[dict] = []
    skipped: dict[str, int] = {}
    for q in questions:
        rec = by_qid.get(q["qid"])
        status = rec["status"] if rec else "missing"
        if rec is None or status != "answered" or not rec.get("answer"):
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


def summarize(rows: list[dict], names=METRICS) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    return {
        m: {"all": metric_summary(rows, m), "answerable": metric_summary(answerable, m)}
        for m in names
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
        http_client=httpx.AsyncClient(transport=transport, timeout=600),  # type: ignore[arg-type]
    )
    modes = {"json_schema": instructor.Mode.JSON_SCHEMA, "json": instructor.Mode.JSON}
    mode_ = modes[mode]
    return llm_factory(
        JUDGE_MODEL, provider="openai", client=client, mode=mode_, max_tokens=JUDGE_MAX_TOKENS
    )


def make_metrics(llm, embeddings, names: tuple[str, ...] = METRICS) -> dict:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithoutReference,
        Faithfulness,
    )

    build = {
        "faithfulness": lambda: Faithfulness(llm=llm),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=llm, embeddings=embeddings, strictness=STRICTNESS
        ),
        "context_precision": lambda: ContextPrecisionWithoutReference(llm=llm),
    }
    return {n: build[n]() for n in names}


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


def full_run(args: argparse.Namespace) -> bool:
    """All samples and all metrics: only such a run writes bench files or prunes the cache."""
    return not args.limit and tuple(args.metrics) == METRICS


def score_split(split: str, mode: str, structured: str, limit, names) -> tuple[list, dict]:
    replay = mode == "replay"
    d = split_dir(split)
    samples = read_jsonl(d / "samples.jsonl")
    if limit:
        samples = samples[:limit]
    judge = JudgeCache(d / "judge.jsonl", mode)
    vectors = VectorCache(d / "vectors.jsonl", mode, None if replay else onnx_embed())
    transport = CachingTransport(judge, extra_body=JUDGE_EXTRA)
    llm = make_llm(transport, replay, structured)
    metrics = make_metrics(llm, make_embeddings(vectors), tuple(names))
    rows = asyncio.run(score_all(metrics, samples))
    full = not limit and tuple(names) == METRICS
    if not replay:  # a full run keeps only what it served; a partial run keeps everything
        judge.compact(prune=full)
        vectors.compact(prune=full)
    stats = {"judge": dict(judge.stats), "vectors": dict(vectors.stats)}
    return rows, stats


def valid(stats: dict) -> bool:
    return stats["judge"].get("misses", 0) == 0 and stats["vectors"].get("misses", 0) == 0


def cmd_run(args: argparse.Namespace) -> dict:
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test split: pass --allow-test")
    if args.split == "test" and args.mode == "record" and not RULE.is_file():
        raise SystemExit(f"commit the rule {RULE} before judging the test split")
    replay = args.mode == "replay"
    rows, stats = score_split(args.split, args.mode, args.structured, args.limit, args.metrics)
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
        "metrics": list(args.metrics),
        "samples": len(rows),
        "summary": summarize(rows, args.metrics),
        "cache": stats,
        "rows": rows,
    }
    if replay:
        body["valid_replay"] = valid(stats)
        recorded = Path(f"bench/eval_{args.split}.json")
        if recorded.is_file() and full_run(args):
            body["same_as_recorded"] = json.loads(recorded.read_text())["rows"] == rows
    return body


def faithfulness_stats(rows: list[dict]) -> dict:
    """Exact (unrounded) mean over scored answers, with the counts the gate compares."""
    values = [
        r["scores"]["faithfulness"] for r in rows if r["scores"].get("faithfulness") is not None
    ]
    return {
        "mean": float(np.mean(values)) if values else None,
        "scored": len(values),
        "failed": len(rows) - len(values),
    }


def gate_failures(baseline: dict, current: dict, max_drop: float = MAX_DROP) -> list[str]:
    """The reasons the gate fails (empty = pass)."""
    reasons = []
    if not current["valid_replay"]:
        reasons.append("cache miss: an answer or prompt changed without being judged locally")
    if current["scored"] < baseline["scored"]:
        reasons.append(f"fewer scored answers: {current['scored']} < {baseline['scored']}")
    if current["failed"] > baseline["failed"]:
        reasons.append(f"more failed scores: {current['failed']} > {baseline['failed']}")
    if current["mean"] is None:
        reasons.append("no faithfulness score")
    elif round(baseline["mean"] - current["mean"], 9) > max_drop:
        drop = baseline["mean"] - current["mean"]
        reasons.append(
            f"faithfulness dropped {drop:.4f} (> {max_drop}): "
            f"{current['mean']:.4f} vs baseline {baseline['mean']:.4f}"
        )
    return reasons


def cmd_baseline(args: argparse.Namespace) -> dict:
    source = Path(f"bench/eval_{args.split}.json")
    run = json.loads(source.read_text())
    if run.get("mode") != "record":
        raise SystemExit(f"{source} is not a recording run")
    base = {"split": args.split, "source": str(source), "rule": str(RULE), "max_drop": MAX_DROP}
    base |= faithfulness_stats(run["rows"])
    BASELINE.write_text(json.dumps(base, indent=2) + "\n")
    return {"baseline": str(BASELINE), **base}


def cmd_gate(args: argparse.Namespace) -> dict:
    base = json.loads(BASELINE.read_text())
    rows, stats = score_split(base["split"], "replay", "json_schema", None, ("faithfulness",))
    current = faithfulness_stats(rows) | {"valid_replay": valid(stats)}
    failures = gate_failures(base, current, base["max_drop"])
    return {
        "baseline": base,
        "current": current,
        "cache": stats,
        "passed": not failures,
        "failures": failures,
    }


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
    r.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    b = sub.add_parser("baseline", help="bench/eval_<split>.json -> bench/eval_baseline.json")
    b.add_argument("--split", choices=["dev", "test"], default="test")
    sub.add_parser("gate", help="replay faithfulness against the baseline (exit 1 on failure)")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    commands = {"samples": cmd_samples, "run": cmd_run, "baseline": cmd_baseline, "gate": cmd_gate}
    body = commands[args.command](args)
    record = {
        "command": " ".join(["python -m filinglens.eval.rag", *argv]),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    if args.command == "run" and full_run(args):
        suffix = "_replay" if args.mode == "replay" else ""
        out = Path(f"bench/eval_{args.split}{suffix}.json")
        out.write_text(json.dumps(record, indent=2) + "\n")
    shown = {k: v for k, v in record.items() if k != "rows"}
    print(json.dumps(shown, indent=2))
    if args.command == "gate" and not body["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
