"""Answer quality vs context budget on ret-dev (FL-M6 T9).

The crew's writer sees the context that `agents.context.build_context` builds at a token budget.
This measures what each budget in BUDGETS (2k / 4k / 8k / 16k student tokens) buys, on FL-M3's
ret-dev questions (gold/retrieval/queries.dev.jsonl: 182 synthetic questions, 77 companies, chunks
graded automatically). Dev only: the budget is chosen here, then written into
bench/m6_crew_rule.json before the crew's test run.

    # the reranker sidecar (agents.rerank serve) must be up for retrieve
    uv run --group api --group agents python -m filinglens.agents.budget retrieve
    uv run --group api --group agents python -m filinglens.agents.budget recall
    set -a; source .env; set +a
    uv run --group api --group agents python -m filinglens.agents.budget answer \
        --max-gemini-calls 320
    uv run --group api --group agents python -m filinglens.agents.budget report

- retrieve: each question's dense top DEPTH (200) within its company, from the tools' store
  (Tools.ranked: int8 ONNX query encoder, exact per-company pgvector search), reranked by the
  sidecar in batches of 50 -> data/interim/agents/budget_hits.jsonl. Company filter only, as in
  FL-M3: with a year filter one filing's chunks would fill even 2k, leaving the budget nothing to
  choose. (The crew does filter by the planned years.)
- recall (no model, all 182 questions): build_context at each budget, counted with the student
  tokenizer. Evidence recall = share of questions whose grade-2 chunk (the source paragraph's
  evidence chunk) is in the context, folded near-copies included (their text is a >= 0.8 overlap
  copy from another year); "graded" = any chunk of grade >= 1. The ceiling is the share with the
  grade-2 chunk anywhere in the 200 candidates.
- answer: Gemini (the crew's writer model) on a seeded sample of SAMPLE (80) questions at each
  budget, 320 calls at most: FL-M5's short-QA rules with numbered excerpts in place of the one
  paragraph (docs/labeling/context_qa_prompt.md), 100 output tokens. Scored by token-F1 against
  FL-M2's synthetic reference answer, as FL-M5's short-QA accuracy was: agreement with
  Qwen3-4B-AWQ's wording, not correctness. Each finished pair is appended at once, so a stopped
  run resumes where it stopped; a failed reply is kept and scored 0 (FL-M5's rule), never retried.
  The run stops at --max-gemini-calls or at the daily quota. The free tier also limits tokens per
  minute, which the backend doesn't enforce, so each budget runs at rpm_for(budget).
- report: bench/context_budget.csv, bench/context_budget.png, bench/context_budget.json.

Selection rule, fixed in this file before the answer run: SELECTION_RULE.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.agents.context import BUDGETS, Context, Counter, build_context
from filinglens.agents.score import wilson

DEPTH = 200
SAMPLE = 80
SEED = 20261128
QUERIES = Path("gold/retrieval/queries.dev.jsonl")
REFERENCES = Path("gold/synthetic/risk_qa.train.jsonl")
PROMPT = Path("docs/labeling/context_qa_prompt.md")
WORK = Path("data/interim/agents")
HITS = WORK / "budget_hits.jsonl"
ANSWERS = WORK / "budget_answers.jsonl"
# FL-M5 short QA, Gemini with the source paragraph given (router_inputs qa): the same 80 questions
# read from it give the "paragraph given" line on the chart, with no new calls
FL_M5_QA = Path("data/interim/serve/qa_dev_gemini-gemini-3.1-flash-lite.jsonl")
BENCH = Path("bench")
GEMINI_MODEL = "gemini-3.1-flash-lite"  # the crew's writer (crew.GEMINI_MODEL)
GEMINI_RPD = 500
MAX_RPM = 15  # free tier, AI Studio (26 Nov)
TPM_TARGET = 200_000  # 80% of the free tier's 250,000 input tokens per minute
GEMINI_PER_STUDENT = 1.3  # Gemini tokens per student token, with margin (T7 trace: 2,584 / 2,128)
PROMPT_OVERHEAD = 400  # system prompt, question and headers, in Gemini tokens
QA_MAX_TOKENS = 100  # as FL-M5's short QA
BOOTSTRAP = 2000
HIT_FIELDS = (
    "rank",
    "chunk_id",
    "fiscal_year",
    "filing_url",
    "heading",
    "text",
    "dense_score",
    "rerank_score",
)
SELECTION_RULE = (
    "On the ret-dev sample, the smallest budget whose paired token-F1 difference to the "
    "highest-scoring budget has a 95% bootstrap CI (2,000 resamples of questions, seed 0) that "
    "includes 0. Evidence recall is reported beside it and does not choose."
)

Chat = Callable[[list[dict], Any, int], Awaitable[Any]]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rpm_for(budget: int) -> int:
    """Requests per minute that keep a budget's prompts under TPM_TARGET tokens per minute."""
    per_call = GEMINI_PER_STUDENT * budget + PROMPT_OVERHEAD
    return max(1, min(MAX_RPM, int(TPM_TARGET // per_call)))


def sample(queries: Sequence[dict], n: int = SAMPLE, seed: int = SEED) -> list[dict]:
    """n questions in a fixed order: sha256(seed:query_id), so adding queries can't reshuffle."""
    key = lambda q: hashlib.sha256(f"{seed}:{q['query_id']}".encode()).hexdigest()  # noqa: E731
    return sorted(queries, key=key)[:n]


def evidence(ctx: Context, grades: dict[str, int]) -> dict:
    """Is the grade-2 chunk (or any graded chunk) among the context's chunks, folded ones too?"""
    present: dict[str, bool] = {}
    for ex in ctx.excerpts:
        for cid in ex.chunk_ids:
            present[cid] = present.get(cid, False) or ex.truncated
    grade2 = [c for c, g in grades.items() if g == 2]
    found = [c for c in grade2 if c in present]
    return {
        "grade2": bool(found),
        "grade2_only_in_cut_excerpt": bool(found) and all(present[c] for c in found),
        "graded": any(c in present for c in grades),
    }


def conversation(q: dict, ctx: Context, system: str) -> list[dict]:
    user = (
        f"Ticker: {q['ticker']}\nFiscal year: FY{q['period_year']}\n\n"
        f"EXCERPTS:\n{ctx.text}\n\nQUESTION: {q['question']}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def paired_ci(a: Sequence[float], b: Sequence[float], n: int = BOOTSTRAP, seed: int = 0) -> list:
    """95% percentile-bootstrap CI of mean(a - b), resampling questions (paired)."""
    import numpy as np

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def choose(scores: dict[int, list[float]]) -> tuple[int, int, dict[int, list]]:
    """SELECTION_RULE: (chosen budget, best budget, CI of the difference to the best per budget)."""
    means = {b: sum(s) / len(s) for b, s in scores.items()}
    best = max(sorted(means), key=lambda b: means[b])  # ties: the smaller budget
    cis = {b: paired_ci(scores[b], scores[best]) for b in sorted(scores)}
    chosen = next(b for b in sorted(scores) if b == best or cis[b][0] <= 0 <= cis[b][1])
    return chosen, best, cis


# ---------------------------------------------------------------- retrieve


async def retrieve(tools, queries: Sequence[dict], depth: int = DEPTH) -> list[dict]:
    rows = []
    for i, q in enumerate(queries, start=1):
        res = await tools.ranked(q["ticker"], q["question"], depth=depth)
        if not res["reranked"]:
            raise SystemExit("the reranker sidecar is needed: start `agents.rerank serve`")
        hits = [{k: h[k] for k in HIT_FIELDS} | {"ticker": q["ticker"]} for h in res["hits"]]
        rows.append({"query_id": q["query_id"], "candidates": res["candidates"], "hits": hits})
        if i % 20 == 0 or i == len(queries):
            print(f"retrieve: {i}/{len(queries)}", file=sys.stderr, flush=True)
    return rows


def run_retrieve(args) -> dict:
    from filinglens.agents.rerank import RERANK_URL, HttpReranker
    from filinglens.agents.tools import local_tools

    queries = read_jsonl(QUERIES)
    tools = local_tools(RERANK_URL)
    reranker = tools.reranker
    assert isinstance(reranker, HttpReranker)  # local_tools makes one when it gets a URL

    async def go() -> list[dict]:
        await reranker.health()  # fails fast if the sidecar isn't up
        try:
            return await retrieve(tools, queries)
        finally:
            await reranker.aclose()

    rows = asyncio.run(go())
    WORK.mkdir(parents=True, exist_ok=True)
    HITS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = [r["candidates"] for r in rows]
    return {
        "questions": len(rows),
        "depth": DEPTH,
        "candidates_min": min(counts),
        "candidates_mean": round(sum(counts) / len(counts), 1),
        "questions_below_depth": sum(c < DEPTH for c in counts),
        "hits": str(HITS),
    }


# ---------------------------------------------------------------- recall


def recall_rows(queries: Sequence[dict], hits: dict[str, list[dict]], count: Counter) -> list:
    rows = []
    for q in queries:
        h = hits[q["query_id"]]
        ceiling = any(q["grades"].get(x["chunk_id"]) == 2 for x in h)
        for budget in BUDGETS:
            ctx = build_context(h, budget, count)
            rows.append(
                {
                    "query_id": q["query_id"],
                    "budget": budget,
                    "ceiling": ceiling,
                    **evidence(ctx, q["grades"]),
                    **{k: ctx.stats[k] for k in ("tokens_used", "excerpts_used")},
                    "near_copies_folded": ctx.stats["near_copies_folded"],
                    "left_out": ctx.stats["excerpts_left_out"],
                }
            )
    return rows


def summarize_recall(rows: Sequence[dict]) -> dict:
    out = {}
    for budget in BUDGETS:
        r = [x for x in rows if x["budget"] == budget]
        n = len(r)
        g2 = sum(x["grade2"] for x in r)
        graded = sum(x["graded"] for x in r)
        out[str(budget)] = {
            "questions": n,
            "recall_grade2": round(g2 / n, 4),
            "recall_grade2_ci95": wilson(g2, n),
            "recall_graded": round(graded / n, 4),
            "recall_graded_ci95": wilson(graded, n),
            "grade2_only_in_cut_excerpt": sum(x["grade2_only_in_cut_excerpt"] for x in r),
            "ceiling_grade2_in_candidates": round(sum(x["ceiling"] for x in r) / n, 4),
            "tokens_used_mean": round(sum(x["tokens_used"] for x in r) / n, 1),
            "excerpts_used_mean": round(sum(x["excerpts_used"] for x in r) / n, 2),
            "near_copies_folded_mean": round(sum(x["near_copies_folded"] for x in r) / n, 2),
            "contexts_full": sum(x["left_out"] > 0 for x in r),
        }
    return out


def load_hits() -> dict[str, list[dict]]:
    if not HITS.exists():
        raise SystemExit(f"{HITS} missing: run `budget retrieve` first")
    return {r["query_id"]: r["hits"] for r in read_jsonl(HITS)}


def run_recall(args) -> dict:
    from filinglens.agents.context import student_counter

    queries = read_jsonl(QUERIES)
    rows = recall_rows(queries, load_hits(), student_counter())
    picked = {q["query_id"] for q in sample(queries)}
    return {
        "questions": len(queries),
        "tokenizer": "student (data/interim/serve/gptq-w4a16/tokenizer.json)",
        "all": summarize_recall(rows),
        "sample": summarize_recall([r for r in rows if r["query_id"] in picked]),
        "sample_query_ids": sorted(picked),
    }


# ---------------------------------------------------------------- answer


def done_pairs(path: Path) -> set[tuple[str, int]]:
    return {(r["query_id"], r["budget"]) for r in read_jsonl(path)} if path.exists() else set()


async def answer_all(
    items: Sequence[dict],
    hits: dict[str, list[dict]],
    count: Counter,
    system: str,
    make_chat: Callable[[int], tuple[Chat, Callable[[], Awaitable[None]]]],
    max_calls: int,
    out: Path,
    budgets: Sequence[int] = BUDGETS,
) -> dict:
    """Budget by budget, question by question; one JSON line per finished pair.

    `make_chat(rpm)` gives (chat, close) for one budget's backend. Pairs already in `out` are
    skipped. A quota error stops the run and is not recorded (the pair is still to do)."""
    from filinglens.serve.router_inputs import token_f1

    done = done_pairs(out)
    calls, stopped = 0, None
    with out.open("a") as f:
        for budget in budgets:
            todo = [q for q in items if (q["query_id"], budget) not in done]
            if not todo:
                continue
            chat, close = make_chat(rpm_for(budget))
            try:
                for q in todo:
                    if calls >= max_calls:
                        stopped = f"--max-gemini-calls {max_calls} reached"
                        break
                    ctx = build_context(hits[q["query_id"]], budget, count)
                    reply = await chat(conversation(q, ctx, system), None, QA_MAX_TOKENS)
                    calls += 1
                    if reply.error and reply.error.startswith("quota:"):
                        stopped = reply.error
                        break
                    row = {
                        "query_id": q["query_id"],
                        "budget": budget,
                        "answer": reply.text,
                        "error": reply.error,
                        "token_f1": 0.0
                        if reply.error
                        else round(token_f1(reply.text, q["reference"]), 4),
                        "student_tokens": ctx.tokens,
                        "excerpts": len(ctx.excerpts),
                        "prompt_tokens": reply.prompt_tokens,
                        "output_tokens": reply.output_tokens,
                        "thinking_tokens": reply.thinking_tokens,
                        "latency_s": round(reply.latency_s, 4),
                        "finish_reason": reply.finish_reason,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            finally:
                await close()
            if stopped:
                break
    return {"calls": calls, "stopped": stopped, "pairs_done": len(done_pairs(out))}


def answer_items(queries: Sequence[dict], references: Sequence[dict]) -> list[dict]:
    refs = {r["qa_id"]: r["answer"] for r in references}
    missing = [q["query_id"] for q in queries if q["query_id"] not in refs]
    if missing:
        raise SystemExit(f"{len(missing)} questions without a reference answer: {missing[:3]}")
    return [q | {"reference": refs[q["query_id"]]} for q in queries]


def run_answer(args) -> dict:
    from filinglens.agents.context import student_counter
    from filinglens.serve.backends import DailyQuota, GeminiBackend

    items = answer_items(sample(read_jsonl(QUERIES)), read_jsonl(REFERENCES))
    hits = load_hits()
    pairs = {(q["query_id"], b) for q in items for b in BUDGETS}
    todo = len(pairs - done_pairs(ANSWERS))
    planned = min(todo, args.max_gemini_calls)
    remaining = DailyQuota(GEMINI_RPD).limit - DailyQuota(GEMINI_RPD).used()
    if remaining < planned:
        raise SystemExit(
            f"{planned} calls planned, {remaining} left today (PT): run after midnight"
        )
    print(f"pairs to do: {todo}; calls planned: {planned}; quota left today: {remaining}")

    def make_chat(rpm: int):
        backend = GeminiBackend.from_env(GEMINI_MODEL, rpm, GEMINI_RPD)
        print(f"budget run at {rpm} requests/min", file=sys.stderr, flush=True)
        return backend.chat, backend.transport.aclose

    WORK.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(
        answer_all(
            items,
            hits,
            student_counter(),
            PROMPT.read_text(),
            make_chat,
            args.max_gemini_calls,
            ANSWERS,
        )
    )
    return {
        "model": GEMINI_MODEL,
        "prompt": str(PROMPT),
        "rpm": {str(b): rpm_for(b) for b in BUDGETS},
        "planned_calls": planned,
        **result,
        "answers": str(ANSWERS),
    }


# ---------------------------------------------------------------- report

COLUMNS = [
    "budget",
    "questions",
    "token_f1_mean",
    "token_f1_ci_low",
    "token_f1_ci_high",
    "diff_vs_best",
    "diff_ci_low",
    "diff_ci_high",
    "recall_grade2_all",
    "recall_grade2_sample",
    "recall_graded_all",
    "student_tokens_mean",
    "gemini_prompt_tokens_mean",
    "excerpts_mean",
    "failed",
    "latency_p95_s",
]


def report_rows(answers: Sequence[dict], recall: dict, items: Sequence[dict]) -> tuple:
    from filinglens.serve.loadgen import percentiles
    from filinglens.serve.router_inputs import bootstrap_mean

    ids = [q["query_id"] for q in items]
    by = {(r["query_id"], r["budget"]): r for r in answers}
    missing = [(i, b) for i in ids for b in BUDGETS if (i, b) not in by]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids) * len(BUDGETS)} pairs not answered yet")
    scores = {b: [by[(i, b)]["token_f1"] for i in ids] for b in BUDGETS}
    chosen, best, cis = choose(scores)
    rows = []
    for b in BUDGETS:
        r = [by[(i, b)] for i in ids]
        ok = [x for x in r if x["error"] is None]
        mean = sum(scores[b]) / len(ids)
        ci = bootstrap_mean(scores[b])
        diff = mean - sum(scores[best]) / len(ids)
        rows.append(
            {
                "budget": b,
                "questions": len(ids),
                "token_f1_mean": round(mean, 4),
                "token_f1_ci_low": ci[0],
                "token_f1_ci_high": ci[1],
                "diff_vs_best": round(diff, 4),
                "diff_ci_low": cis[b][0],
                "diff_ci_high": cis[b][1],
                "recall_grade2_all": recall["all"][str(b)]["recall_grade2"],
                "recall_grade2_sample": recall["sample"][str(b)]["recall_grade2"],
                "recall_graded_all": recall["all"][str(b)]["recall_graded"],
                "student_tokens_mean": round(sum(x["student_tokens"] for x in r) / len(r), 1),
                "gemini_prompt_tokens_mean": round(sum(x["prompt_tokens"] for x in ok) / len(ok), 1)
                if ok
                else None,
                "excerpts_mean": round(sum(x["excerpts"] for x in r) / len(r), 2),
                "failed": len(r) - len(ok),
                "latency_p95_s": percentiles([x["latency_s"] for x in ok])["p95"] if ok else None,
            }
        )
    return rows, chosen, best


def paragraph_given(ids: Sequence[str]) -> dict | None:
    """FL-M5's Gemini short QA (source paragraph given) on the same questions, if present."""
    if not FL_M5_QA.exists():
        return None
    f1 = {r["query_id"]: r["token_f1"] for r in read_jsonl(FL_M5_QA)}
    if not all(i in f1 for i in ids):
        return None
    return {"file": str(FL_M5_QA), "token_f1_mean": round(sum(f1[i] for i in ids) / len(ids), 4)}


def plot(rows: Sequence[dict], recall: dict, baseline: dict | None, chosen: int, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    xs = [r["budget"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    f1 = [r["token_f1_mean"] for r in rows]
    err = [
        [r["token_f1_mean"] - r["token_f1_ci_low"] for r in rows],
        [r["token_f1_ci_high"] - r["token_f1_mean"] for r in rows],
    ]
    rec = [recall["all"][str(b)]["recall_grade2"] for b in xs]
    cis = [recall["all"][str(b)]["recall_grade2_ci95"] for b in xs]
    rerr = [
        [v - c[0] for v, c in zip(rec, cis, strict=True)],
        [c[1] - v for v, c in zip(rec, cis, strict=True)],
    ]
    n_all = recall["all"][str(xs[0])]["questions"]
    panels = (
        (axes[0], f1, err, f"Answer token-F1 ({rows[0]['questions']} ret-dev questions, 95% CI)"),
        (axes[1], rec, rerr, f"Evidence recall: source chunk in context ({n_all}, 95% CI)"),
    )
    for ax, ys, e, title in panels:
        ax.errorbar(
            xs,
            ys,
            yerr=e,
            color=blue,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            capsize=4,
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, labels=[f"{b // 1024}k" for b in xs])
        ax.minorticks_off()
        ax.set_xlabel("Context budget (student tokens)", color=ink)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, 1)
    if baseline:
        y = baseline["token_f1_mean"]
        axes[0].axhline(y, color=muted, linestyle="--", linewidth=1)
        label = f"source paragraph given (FL-M5): {y:.3f}"
        axes[0].annotate(
            label, (xs[0], y), xytext=(0, 5), textcoords="offset points", fontsize=8, color=muted
        )
    ceiling = recall["all"][str(xs[-1])]["ceiling_grade2_in_candidates"]
    axes[1].axhline(ceiling, color=muted, linestyle=":", linewidth=1)
    label = f"in the {DEPTH} candidates: {ceiling:.3f}"
    axes[1].annotate(
        label, (xs[0], ceiling), xytext=(0, 5), textcoords="offset points", fontsize=8, color=muted
    )
    i = xs.index(chosen)
    axes[0].annotate(
        "chosen",
        (chosen, f1[i]),
        xytext=(0, -24),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=ink,
    )
    fig.suptitle(
        "Context budget sweep (FL-M6 T9): Gemini 3.1 Flash-Lite writer, ret-dev only",
        fontsize=11,
        color=ink,
        x=0.01,
        ha="left",
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_report(args) -> dict:
    recall_path = BENCH / "context_budget_recall.json"
    if not recall_path.exists():
        raise SystemExit(f"{recall_path} missing: run `budget recall` first")
    recall = json.loads(recall_path.read_text())
    items = sample(read_jsonl(QUERIES))
    rows, chosen, best = report_rows(read_jsonl(ANSWERS), recall, items)
    with (BENCH / "context_budget.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows([{k: "" if r[k] is None else r[k] for k in COLUMNS} for r in rows])
    baseline = paragraph_given([q["query_id"] for q in items])
    plot(rows, recall, baseline, chosen, BENCH / "context_budget.png")
    return {
        "selection_rule": SELECTION_RULE,
        "best_budget": best,
        "chosen_budget": chosen,
        "rows": rows,
        "paragraph_given": baseline,
        "references": "synthetic (Qwen/Qwen3-4B-AWQ, FL-M2); agreement with its wording",
        "csv": "bench/context_budget.csv",
        "chart": "bench/context_budget.png",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["retrieve", "recall", "answer", "report"])
    parser.add_argument("--max-gemini-calls", type=int, default=None)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.step == "answer" and args.max_gemini_calls is None:
        raise SystemExit("answer needs --max-gemini-calls (the planned maximum)")
    steps = {"retrieve": run_retrieve, "recall": run_recall, "answer": run_answer}
    body = steps.get(args.step, run_report)(args)
    out = BENCH / f"context_budget_{args.step}.json" if args.step != "report" else None
    result = {
        "command": " ".join(["python -m filinglens.agents.budget", *argv]),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    (out or BENCH / "context_budget.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.step != "recall":
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "sample_query_ids"}, indent=2))


if __name__ == "__main__":
    main()
