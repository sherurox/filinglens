"""Drift inputs: 2019 vs 2025 risk-factor paragraphs, their text features and the served student's
category and confidence (FL-M7 T5; the Evidently report is T6).

Panel: companies with at least one eligible Item 1A paragraph in FY2019 and in FY2025 (fiscal year
= the year of the 10-K's report date, as everywhere in FilingLens), so a change between the years
is a change in what the same companies write, not in which companies are in the corpus. Eligible:
at least 40 words and not a bullet fragment (the FL-M2 gold-sample rule). Sample: up to 4
paragraphs per company and year, drawn with a seed per (company, year), so a cell's draw never
depends on the other cells.

Text features per paragraph: words, share of words with a digit, and one flag per FL-M6 theme
(agents.questions.THEMES: the same regexes the analyst questions were built from).

Extraction: the FL-M5 served student (vLLM, build gptq-w4a16, the router's extraction backend),
with the FL-M4 prompt and schema (silver_label.messages and schema, docs/labeling/silver_prompt.md)
and the paragraph's earlier-year candidates (teacher_inputs.first_seen), greedy, thinking off, as
extract_risks calls it. vLLM is asked for the top-20 log-probabilities of every generated token,
with token ids instead of strings (return_tokens_as_token_ids), and kaggle_teacher.build_record
turns them into the category and its confidence exactly as for the FL-M4 teacher labels: the step
where the category value starts, each category's first token in context, renormalized with
train.confidence.category_confidence. Requests run 8 at a time, so outputs can differ slightly from
unbatched decoding (FL-M4 found batch-dependent numerics); the drift compares two years run the
same way, which this doesn't bias.

    uv run python -m filinglens.eval.drift sample
    uv run --group api python -m filinglens.eval.drift extract --limit 3     # smoke test
    uv run --group api python -m filinglens.eval.drift extract
    uv run python -m filinglens.eval.drift build
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import shlex
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.agents.questions import THEMES
from filinglens.extract.silver_label import messages, schema
from filinglens.serve.backends import openai_body
from filinglens.train.kaggle_teacher import TOP_K, build_record

CORPUS = Path("data/interim/risk_paragraphs.parquet")
PROMPT = Path("docs/labeling/silver_prompt.md")
BUILD = "gptq-w4a16"
TOKENIZER = Path("data/interim/serve") / BUILD / "tokenizer.json"
URL = "http://127.0.0.1:58000"
OUT = Path("data/interim/eval")
SAMPLE = OUT / "drift_sample.jsonl"
EXTRACT = OUT / "drift_extract.jsonl"
ROWS = OUT / "drift_rows.parquet"
YEARS = (2019, 2025)  # spec M7.3: reference and current
PER_COMPANY_YEAR = 4
MIN_WORDS = 40
BULLET = re.compile(r"^\s*[•●▪·\-–]")
SEED = 20261129
CONCURRENCY = 8
MAX_TOKENS = 400  # as extract.fields.generate
TIMEOUT_S = 120.0
THEME_RES = {name: re.compile(pattern, re.IGNORECASE) for name, (_, pattern) in THEMES.items()}
DIGIT = re.compile(r"\d")


# ---------------------------------------------------------------- panel, sample, features


def eligible(row: dict) -> bool:
    return int(row["n_words"]) >= MIN_WORDS and not BULLET.match(row["text"])


def panel(rows: list[dict], years: tuple[int, int] = YEARS) -> list[int]:
    """CIKs with at least one eligible paragraph in each of the two years, sorted."""
    have = {y: {int(r["cik"]) for r in rows if int(r["period_year"]) == y and eligible(r)}
            for y in years}  # fmt: skip
    return sorted(have[years[0]] & have[years[1]])


def draw(rows: list[dict], ciks: list[int], k: int = PER_COMPANY_YEAR, seed: int = SEED) -> list:
    """Up to k eligible paragraphs per (company, year), each cell with its own seeded generator
    over its paragraphs in para_id order; output sorted by (year, cik, para_id)."""
    cells: dict[tuple[int, int], list[dict]] = {}
    wanted = set(ciks)
    for r in rows:
        cik, year = int(r["cik"]), int(r["period_year"])
        if cik in wanted and year in YEARS and eligible(r):
            cells.setdefault((cik, year), []).append(r)
    out = []
    for (cik, year), cell in sorted(cells.items()):
        cell = sorted(cell, key=lambda r: r["para_id"])
        rng = random.Random(f"{seed}:{cik}:{year}")
        out += rng.sample(cell, min(k, len(cell)))
    return sorted(out, key=lambda r: (int(r["period_year"]), int(r["cik"]), r["para_id"]))


def text_features(text: str) -> dict:
    """Words, share of words containing a digit, and one 0/1 flag per FL-M6 theme."""
    words = text.split()
    out = {
        "n_words": len(words),
        "digit_word_share": round(sum(bool(DIGIT.search(w)) for w in words) / len(words), 4)
        if words
        else 0.0,
    }
    for name, pattern in THEME_RES.items():
        out[f"theme_{name}"] = int(bool(pattern.search(text)))
    return out


# ---------------------------------------------------------------- the served student


def request_body(conv: list[dict], model: str = BUILD) -> dict:
    """extract_risks' request (openai_body: greedy, seed 0, thinking off, the JSON schema), plus
    the top-20 log-probabilities per token, with token ids ("token_id:123") instead of strings."""
    body = openai_body(conv, schema(), MAX_TOKENS, model)
    return body | {"logprobs": True, "top_logprobs": TOP_K, "return_tokens_as_token_ids": True}


def token_id(token: str) -> int:
    """vLLM's "token_id:123" form -> 123. Raises ValueError for any other form."""
    prefix, _, number = token.partition(":")
    if prefix != "token_id" or not number.lstrip("-").isdigit():
        raise ValueError(f"expected 'token_id:<n>', got {token!r} (return_tokens_as_token_ids?)")
    return int(number)


def parse_choice(body: dict) -> tuple[str, list[int], list[dict[int, float]], str | None]:
    """(text, generated ids, top log-probabilities per step, finish reason) of one completion."""
    choice = (body.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    content = (choice.get("logprobs") or {}).get("content") or []
    ids = [token_id(step["token"]) for step in content]
    tops = [{token_id(t["token"]): float(t["logprob"]) for t in step.get("top_logprobs") or []}
            for step in content]  # fmt: skip
    return text, ids, tops, choice.get("finish_reason")


KEEP = ("para_id", "category", "severity", "first_seen_year", "unsure", "valid", "problems",
        "confidence", "confidence_error", "first_token_consistent")  # fmt: skip


def slim(record: dict, task: dict) -> dict:
    """The fields the drift report needs (no prompt text, no raw top-20)."""
    out = {k: record.get(k) for k in KEEP}
    chosen = record.get("category")
    conf = record.get("confidence") or {}
    out["chosen_confidence"] = conf.get(chosen) if record.get("valid") else None
    out["category_step_lead"] = (record.get("category_step") or {}).get("lead")
    out["period_year"] = task["period_year"]
    return out


async def extract_one(task: dict, post: Callable, decode, encode, system_prompt: str) -> dict:
    """One paragraph through the served student. A failed request is a record with `error`."""
    conv = messages(task, system_prompt)
    started = time.perf_counter()
    try:
        status, body = await post(request_body(conv))
    except Exception as error:  # transport failure: recorded, the run goes on
        return {"para_id": task["para_id"], "period_year": task["period_year"],
                "error": f"transport: {type(error).__name__}"}  # fmt: skip
    seconds = round(time.perf_counter() - started, 3)
    if status != 200:
        return {"para_id": task["para_id"], "period_year": task["period_year"],
                "error": f"HTTP {status}: {str(body)[:200]}"}  # fmt: skip
    text, ids, tops, finish = parse_choice(body)
    record = build_record(task, text, ids, tops, decode, encode, BUILD)
    usage = body.get("usage") or {}
    return slim(record, task) | {
        "finish_reason": finish,
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "seconds": seconds,
        "error": None,
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def run_extract(
    tasks: list[dict], post: Callable, decode, encode, system_prompt: str, out: Path,
    concurrency: int = CONCURRENCY,
) -> dict:  # fmt: skip
    """Every task not yet in `out` (successful records only count as done), `concurrency` at a
    time, each record appended as it finishes (resumable, like the hallucination runner)."""
    done = {r["para_id"] for r in read_jsonl(out) if r.get("error") is None}
    todo = [t for t in tasks if t["para_id"] not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    slots = asyncio.Semaphore(concurrency)
    counts: Counter = Counter()
    started = time.perf_counter()

    async def one(task: dict) -> None:
        async with slots:
            rec = await extract_one(task, post, decode, encode, system_prompt)
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts["error" if rec.get("error") else "ok"] += 1

    await asyncio.gather(*(one(t) for t in todo))
    return {"already_done": len(done), "sent": len(todo), **dict(counts),
            "wall_s": round(time.perf_counter() - started, 1)}  # fmt: skip


# ---------------------------------------------------------------- the rows for T6


def drift_rows(sample: list[dict], records: list[dict]) -> list[dict]:
    """One row per sampled paragraph: its year, sector, text features and the extraction (the
    last successful record per paragraph; "missing" if none). An invalid answer's category is
    "invalid" and it has no confidence."""
    latest = {r["para_id"]: r for r in records if r.get("error") is None}
    out = []
    for t in sample:
        r = latest.get(t["para_id"])
        if r is None:
            category, conf, ok = "missing", None, False
        else:
            ok = bool(r["valid"])
            category = r["category"] if ok else "invalid"
            conf = r["chosen_confidence"]
        out.append(
            {"para_id": t["para_id"], "cik": t["cik"], "sector": t["sector"],
             "period_year": t["period_year"], **text_features(t["text"]), "category": category,
             "chosen_confidence": conf, "valid": ok}
        )  # fmt: skip
    return out


def sha256_lines(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


# ---------------------------------------------------------------- command line


def cmd_sample(args: argparse.Namespace) -> dict:
    import pandas as pd

    from filinglens.train.teacher_inputs import candidate_index, first_seen

    corpus = pd.read_parquet(CORPUS)
    cols = ["para_id", "cik", "ticker", "sector", "period_year", "accession", "heading", "text",
            "n_words"]  # fmt: skip
    rows = corpus[cols].to_dict("records")
    ciks = panel(rows)
    picked = draw(rows, ciks)
    by_cik = {
        cik: candidate_index(corpus[corpus["cik"] == cik]) for cik in {r["cik"] for r in picked}
    }
    tasks = []
    for task_no, r in enumerate(picked, start=1):  # silver_label.parse needs a task number
        task: dict[str, Any] = {"task_no": task_no}
        task |= {k: (int(r[k]) if k in ("cik", "period_year", "n_words") else r[k]) for k in cols}
        task["first_seen"] = first_seen(task, by_cik[r["cik"]])
        tasks.append(task)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    per_year = Counter(t["period_year"] for t in tasks)
    cells = Counter((t["sector"], t["period_year"]) for t in tasks)
    return {
        "corpus": str(CORPUS),
        "years": list(YEARS),
        "rule": f"eligible = >= {MIN_WORDS} words, not a bullet; panel = eligible in both years;"
        f" up to {PER_COMPANY_YEAR} per company and year, seed {SEED} per cell",
        "panel_companies": len(ciks),
        "paragraphs": len(tasks),
        "per_year": {str(y): per_year[y] for y in YEARS},
        "per_sector_year": {f"{s} {y}": n for (s, y), n in sorted(cells.items())},
        "para_ids_sha256": sha256_lines([t["para_id"] for t in tasks]),
        "sample": str(SAMPLE),
    }  # fmt: skip


def cmd_extract(args: argparse.Namespace) -> dict:
    import httpx
    from tokenizers import Tokenizer

    tasks = read_jsonl(SAMPLE)
    if not tasks:
        raise SystemExit(f"no sample at {SAMPLE}: run `sample` first")
    if args.limit:
        tasks = tasks[: args.limit]
    tok = Tokenizer.from_file(str(TOKENIZER))

    def decode(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=False)

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    async def go() -> dict:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:

            async def post(body: dict) -> tuple[int, dict]:
                r = await client.post(URL + "/v1/chat/completions", json=body)
                try:
                    return r.status_code, r.json()
                except ValueError:
                    return r.status_code, {"non_json_body": r.text[:200]}

            return await run_extract(tasks, post, decode, encode, PROMPT.read_text(), EXTRACT)

    run = asyncio.run(go())
    records = [r for r in read_jsonl(EXTRACT) if r.get("error") is None]
    return {
        "server": URL,
        "model": BUILD,
        "tasks": len(tasks),
        **run,
        "records_ok_total": len(records),
        "first_token_consistent": sum(r["first_token_consistent"] is True for r in records),
        "first_token_inconsistent": sum(r["first_token_consistent"] is False for r in records),
        "confidence_errors": dict(
            Counter(r["confidence_error"] for r in records if r["confidence_error"])
        ),  # fmt: skip
        "valid": sum(bool(r["valid"]) for r in records),
        "category_step_leads": dict(Counter(repr(r["category_step_lead"]) for r in records)),
        "extract": str(EXTRACT),
    }


def cmd_build(args: argparse.Namespace) -> dict:
    import pandas as pd

    sample, records = read_jsonl(SAMPLE), read_jsonl(EXTRACT)
    rows = drift_rows(sample, records)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(ROWS, index=False)
    by_year = {y: [r for r in rows if r["period_year"] == y] for y in YEARS}
    return {
        "rows": len(rows),
        "per_year": {str(y): len(v) for y, v in by_year.items()},
        "missing_extraction": sum(r["category"] == "missing" for r in rows),
        "invalid": sum(r["category"] == "invalid" for r in rows),
        "categories_per_year": {
            str(y): dict(Counter(r["category"] for r in v).most_common())
            for y, v in by_year.items()
        },  # fmt: skip
        "sample_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
        "extract_sha256": hashlib.sha256(EXTRACT.read_bytes()).hexdigest(),
        "rows_file": str(ROWS),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample", help="panel + seeded paragraph sample (CPU)")
    e = sub.add_parser("extract", help="served student with log-probabilities (vLLM)")
    e.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke test)")
    sub.add_parser("build", help="rows for the Evidently report + bench/drift_inputs.json")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    body = {"sample": cmd_sample, "extract": cmd_extract, "build": cmd_build}[args.command](args)
    group = " --group api" if args.command == "extract" else ""
    record = {
        "command": " ".join(
            [f"uv run{group} python -m filinglens.eval.drift", *(shlex.quote(a) for a in argv)]
        ),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **body,
    }
    name = {"sample": "drift_sample", "extract": "drift_extract", "build": "drift_inputs"}
    suffix = "_smoke" if args.command == "extract" and args.limit else ""
    out = Path("bench") / f"{name[args.command]}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
