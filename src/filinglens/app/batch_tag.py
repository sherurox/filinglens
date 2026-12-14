"""Batch risk tagging: the served student over every Item 1A paragraph (FL-M9 T2, spec M9.1).

Every paragraph of data/interim/risk_paragraphs.parquet goes through the FL-M5 served student
(vLLM, build gptq-w4a16, the router's extraction backend) with exactly the request extract_risks
and the drift run send: the FL-M4 prompt and schema (silver_label.messages and schema) with the
paragraph's earlier-year candidates (teacher_inputs.first_seen), greedy, seed 0, thinking off,
JSON-schema decoding (serve.backends.openai_body). Log-probabilities aren't requested: the explorer
needs the labels, not their confidence.

Resumable and idempotent:
- Key = sha256(para_id + "\\n" + text): the paragraph's identity and its exact text, so a corpus
  rebuilt with changed text can't reuse an old label.
- A run directory per (build, prompt): data/interim/app/risk_tags/<build>-<prompt sha256[:12]>/.
  Its MANIFEST.json pins the build, the prompt's and the corpus's sha256 and the decoding; a later
  run with any of them different is refused, so one directory never mixes two setups.
- Records are written in shards (part-00001.jsonl, ...) through a temporary file and os.replace,
  so a shard is either complete or absent; a crash loses at most the unflushed buffer, and those
  paragraphs are simply sent again.
- Done = the key has a record without a transport/HTTP error. An answer that isn't valid JSON or
  breaks a rule is a result (counted as invalid, not retried: greedy decoding would repeat it);
  a failed request is retried by the next run.
- One run at a time per directory (an flock on .lock, released by the kernel if the process dies).

Batched decoding is not bit-identical to unbatched decoding (FL-M4), so a label can differ from
what a one-at-a-time run would give; the explorer is descriptive, and the docs say so.

    ~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16      # Terminal A
    uv run python -m filinglens.app.batch_tag run --limit 2000 --note "AC power, Best performance"
    uv run python -m filinglens.app.batch_tag run --note "AC power, Best performance"
    uv run python -m filinglens.app.batch_tag status

--limit N = the first N paragraphs of the fixed order (cik, period_year, accession, para_index),
so rerunning with the same N after an interruption sends only what is missing. Each invocation is
appended to bench/batch_tag_pilot.json (with --limit) or bench/batch_tag.json, with the cumulative
totals of the run directory.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from filinglens.extract.silver_label import messages, parse, schema
from filinglens.serve.backends import openai_body

CORPUS = Path("data/interim/risk_paragraphs.parquet")
PROMPT = Path("docs/labeling/silver_prompt.md")
BUILD = "gptq-w4a16"
URL = "http://127.0.0.1:58000"
ROOT = Path("data/interim/app/risk_tags")
BENCH = Path("bench")
ORDER = ["cik", "period_year", "accession", "para_index"]
MAX_TOKENS = 400  # as extract.fields and eval.drift
CONCURRENCY = 16  # serve.vllm_server's --max-num-seqs
FLUSH_EVERY = 500
TIMEOUT_S = 120.0
SCHEMA_LAST_YEAR = 2025  # silver_label.schema's default: the year enum the student was trained on
KEEP = ("category", "severity", "first_seen_year", "unsure", "valid", "problems")
GPU_QUERY = "temperature.gpu,power.draw,memory.used"

Post = Callable[[dict], Awaitable[tuple[int, dict]]]


# ---------------------------------------------------------------- keys, manifest, shards


def para_key(para_id: str, text: str) -> str:
    return hashlib.sha256(f"{para_id}\n{text}".encode()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_dir(build: str, prompt_text: str, root: Path = ROOT) -> Path:
    return root / f"{build}-{sha256_bytes(prompt_text.encode())[:12]}"


def check_manifest(directory: Path, manifest: dict) -> None:
    """Write the manifest on first use; afterwards refuse any run whose setup differs."""
    path = directory / "MANIFEST.json"
    if path.is_file():
        old = json.loads(path.read_text())
        diff = sorted(k for k in manifest if old.get(k) != manifest[k])
        if diff:
            raise SystemExit(f"{directory} was made with a different setup ({', '.join(diff)}): "
                             "use a new directory instead of mixing two setups")  # fmt: skip
        return
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def shard_paths(directory: Path) -> list[Path]:
    """Complete shards only, in write order (a leftover .tmp from a crash is ignored)."""
    return sorted(directory.glob("part-*.jsonl"))


def read_records(directory: Path) -> list[dict]:
    out = []
    for path in shard_paths(directory):
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def latest_by_key(records: Iterable[dict]) -> dict[str, dict]:
    """One record per key: the last successful one if any, else the last failed one."""
    out: dict[str, dict] = {}
    for r in records:
        old = out.get(r["key"])
        if old is None or r.get("error") is None or old.get("error") is not None:
            out[r["key"]] = r
    return out


def done_keys(directory: Path) -> set[str]:
    return {k for k, r in latest_by_key(read_records(directory)).items() if r.get("error") is None}


class ShardWriter:
    """Buffers records and writes each full buffer as a new shard, atomically."""

    def __init__(self, directory: Path, flush_every: int = FLUSH_EVERY) -> None:
        self.directory, self.flush_every = directory, flush_every
        self.buffer: list[dict] = []
        directory.mkdir(parents=True, exist_ok=True)
        existing = shard_paths(directory)
        self.next_no = int(existing[-1].stem.split("-")[1]) + 1 if existing else 1
        self.written = 0

    def add(self, record: dict) -> None:
        self.buffer.append(record)
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        final = self.directory / f"part-{self.next_no:05d}.jsonl"
        tmp = final.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.buffer))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)  # atomic on one filesystem: the shard is whole or absent
        self.written += len(self.buffer)
        self.buffer, self.next_no = [], self.next_no + 1


class RunLock:
    """An exclusive flock on <dir>/.lock; the kernel releases it if the process dies."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / ".lock"

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise SystemExit(f"another batch_tag run holds {self.path}") from None
        return self

    def __exit__(self, *exc) -> None:
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


# ---------------------------------------------------------------- tasks


def ordered(corpus):
    """The fixed processing order; task_no = position in it (1-based), as silver_label.parse
    needs a task number."""
    frame = corpus.sort_values(ORDER, kind="stable").reset_index(drop=True)
    return frame.assign(task_no=frame.index + 1)


def company_tasks(company, todo: set[str]) -> list[dict]:
    """The tasks of one company's paragraphs whose key is in `todo`, each with its earlier-year
    candidates computed against all of the company's paragraphs (teacher_inputs.first_seen)."""
    from filinglens.train.teacher_inputs import candidate_index, first_seen

    rows = [r for r in company.to_dict("records") if r["key"] in todo]
    if not rows:
        return []
    index = candidate_index(company.sort_values("corpus_pos"))  # corpus order, as teacher_inputs
    tasks = []
    for r in rows:
        task = {
            "task_no": int(r["task_no"]),
            "key": r["key"],
            "para_id": r["para_id"],
            "cik": int(r["cik"]),
            "ticker": r["ticker"],
            "sector": r["sector"],
            "period_year": int(r["period_year"]),
            "heading": r["heading"],
            "text": r["text"],
        }
        task["first_seen"] = first_seen(task, index)
        tasks.append(task)
    return tasks


def task_batches(frame, done: set[str], limit: int | None) -> Iterator[list[dict]]:
    """One list of tasks per company, in order, skipping done keys; `limit` = first N rows of
    the order (not N new tasks), so a rerun with the same N completes the same set."""
    if limit is not None:
        frame = frame.iloc[:limit]
    todo = set(frame["key"]) - done
    for _cik, company in frame.groupby("cik", sort=True):
        batch = company_tasks(company, todo)
        if batch:
            yield batch


# ---------------------------------------------------------------- one request, the run


def request_body(task: dict, system_prompt: str, build: str = BUILD) -> dict:
    return openai_body(messages(task, system_prompt), schema(SCHEMA_LAST_YEAR), MAX_TOKENS, build)


def base_record(task: dict) -> dict:
    return {"key": task["key"], "para_id": task["para_id"], "cik": task["cik"],
            "period_year": task["period_year"]}  # fmt: skip


async def tag_one(task: dict, post: Post, system_prompt: str, build: str = BUILD) -> dict:
    """One paragraph through the served student. A failed request is a record with `error`."""
    started = time.perf_counter()
    try:
        status, body = await post(request_body(task, system_prompt, build))
    except Exception as error:  # transport failure: recorded, retried by the next run
        return base_record(task) | {"error": f"transport: {type(error).__name__}"}
    seconds = round(time.perf_counter() - started, 3)
    if status != 200:
        return base_record(task) | {"error": f"HTTP {status}: {str(body)[:200]}"}
    choice = (body.get("choices") or [{}])[0]
    raw = (choice.get("message") or {}).get("content") or ""
    parsed = parse(raw, task)
    usage = body.get("usage") or {}
    json_ok = not any(p.startswith("invalid JSON") for p in parsed["problems"])
    return (
        base_record(task)
        | {k: parsed.get(k) for k in KEEP}
        | {
            "json_valid": json_ok,
            "raw": None if json_ok else raw[:500],  # kept only to inspect a broken answer
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "seconds": seconds,
            "error": None,
        }
    )


def count(stats: Counter, rec: dict) -> None:
    if rec.get("error"):
        stats["failed"] += 1
        stats["failed:" + rec["error"].split(":")[0]] += 1
        return
    stats["ok"] += 1
    stats["valid" if rec["valid"] else "invalid"] += 1
    stats["invalid_json"] += 0 if rec["json_valid"] else 1
    stats["prompt_tokens"] += rec["prompt_tokens"]
    stats["completion_tokens"] += rec["completion_tokens"]


async def run_tasks(
    batches: Iterator[list[dict]], post: Post, system_prompt: str, writer: ShardWriter,
    stats: Counter, concurrency: int = CONCURRENCY, build: str = BUILD,
) -> None:  # fmt: skip
    """`concurrency` workers pull tasks from a bounded queue; the producer builds each company's
    tasks in a thread, so the event loop keeps the server busy meanwhile. Whatever finished is
    flushed even if the run is interrupted or a worker fails."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=concurrency * 8)

    async def producer() -> None:
        while (batch := await asyncio.to_thread(next, batches, None)) is not None:
            for task in batch:
                await queue.put(task)
        for _ in range(concurrency):
            await queue.put(None)

    async def worker() -> None:
        while (task := await queue.get()) is not None:
            stats["sent"] += 1
            rec = await tag_one(task, post, system_prompt, build)
            count(stats, rec)
            writer.add(rec)

    try:
        await asyncio.gather(producer(), *(worker() for _ in range(concurrency)))
    finally:
        writer.flush()


# ---------------------------------------------------------------- totals, GPU, command line


def totals(directory: Path, frame) -> dict:
    """Cumulative state of the run directory against the (possibly limited) corpus order."""
    latest = latest_by_key(read_records(directory))
    keys = set(frame["key"])
    recs = [latest[k] for k in keys if k in latest]
    ok = [r for r in recs if r.get("error") is None]
    valid = [r for r in ok if r["valid"]]
    return {
        "paragraphs": len(frame),
        "unique_keys": len(keys),
        "done": len(ok),
        "failed_pending": len(recs) - len(ok),
        "not_sent": len(keys) - len(recs),
        "valid": len(valid),
        "invalid": len(ok) - len(valid),
        "invalid_json": sum(not r["json_valid"] for r in ok),
        "invalid_problems": dict(Counter(p for r in ok for p in r["problems"]).most_common()),
        "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in ok).most_common()),
        "categories_valid": dict(Counter(r["category"] for r in valid).most_common()),
        "shards": len(shard_paths(directory)),
    }


def gpu_sample() -> dict | None:
    """One nvidia-smi reading, or None where there is no GPU tool (tests, CI)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.splitlines()[0]  # fmt: skip
        temp, power, mem = (float(x) for x in out.split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"temperature_c": temp, "power_w": power, "memory_used_mib": mem}


async def gpu_monitor(samples: list[dict], every_s: float = 60.0) -> None:
    while True:
        if (s := await asyncio.to_thread(gpu_sample)) is not None:
            samples.append(s)
        await asyncio.sleep(every_s)


def load_frame(corpus_path: Path):
    import pandas as pd

    corpus = pd.read_parquet(corpus_path)
    corpus = corpus.assign(corpus_pos=range(len(corpus)))  # first_seen breaks ties by this order
    if corpus["para_id"].duplicated().any():
        raise SystemExit("duplicate para_id in the corpus")
    if int(corpus["period_year"].max()) > SCHEMA_LAST_YEAR:
        raise SystemExit(
            f"a paragraph after {SCHEMA_LAST_YEAR}: the schema's year enum would reject its "
            "first_seen_year; extend SCHEMA_LAST_YEAR on purpose"
        )
    frame = ordered(corpus)
    pairs = zip(frame["para_id"], frame["text"], strict=True)
    return frame.assign(key=[para_key(p, t) for p, t in pairs])


def manifest_for(args, prompt_text: str) -> dict:
    return {
        "build": args.build,
        "prompt": str(args.prompt),
        "prompt_sha256": sha256_bytes(prompt_text.encode()),
        "corpus": str(args.corpus),
        "corpus_sha256": sha256_bytes(args.corpus.read_bytes()),
        "max_tokens": MAX_TOKENS,
        "schema_last_year": SCHEMA_LAST_YEAR,
        "decoding": "greedy, seed 0, thinking off, JSON schema (serve.backends.openai_body)",
        "key": "sha256(para_id + newline + text)",
    }


def cmd_run(args: argparse.Namespace) -> tuple[dict, int]:
    import httpx

    prompt_text = args.prompt.read_text()
    directory = run_dir(args.build, prompt_text, args.root)
    frame = load_frame(args.corpus)
    check_manifest(directory, manifest_for(args, prompt_text))
    stats: Counter = Counter()
    samples: list[dict] = []
    started = time.perf_counter()
    interrupted = False

    async def go() -> None:
        limits = httpx.Limits(max_connections=args.concurrency)
        async with httpx.AsyncClient(timeout=TIMEOUT_S, limits=limits) as client:

            async def post(body: dict) -> tuple[int, dict]:
                r = await client.post(args.url + "/v1/chat/completions", json=body)
                try:
                    return r.status_code, r.json()
                except ValueError:
                    return r.status_code, {"non_json_body": r.text[:200]}

            monitor = asyncio.create_task(gpu_monitor(samples))
            try:
                await run_tasks(task_batches(frame, done, args.limit), post, prompt_text,
                                writer, stats, args.concurrency, args.build)  # fmt: skip
            finally:
                monitor.cancel()

    with RunLock(directory):
        done = done_keys(directory)
        writer = ShardWriter(directory, args.flush_every)
        try:
            asyncio.run(go())
        except KeyboardInterrupt:
            interrupted = True  # run_tasks' finally has flushed what finished
    wall = time.perf_counter() - started
    limited = frame.iloc[: args.limit] if args.limit is not None else frame
    temps = [s["temperature_c"] for s in samples]
    run = {
        "started_utc": args.started_utc,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": args.note,
        "interrupted": interrupted,
        "server": args.url,
        "build": args.build,
        "concurrency": args.concurrency,
        "already_done_at_start": len(done),
        "this_run": dict(sorted(stats.items())),
        "records_written": writer.written,
        "wall_s": round(wall, 1),
        "requests_per_s": round(stats["sent"] / wall, 3) if wall else None,
        "completion_tokens_per_s": round(stats["completion_tokens"] / wall, 1) if wall else None,
        "gpu": {
            "samples": len(samples),
            "temperature_c_max": max(temps, default=None),
            "first": samples[0] if samples else None,
            "last": samples[-1] if samples else None,
        },  # fmt: skip
    }
    return {"run_dir": str(directory), "run": run, "totals": totals(directory, limited)}, (
        130 if interrupted else 0
    )


def cmd_status(args: argparse.Namespace) -> dict:
    prompt_text = args.prompt.read_text()
    directory = run_dir(args.build, prompt_text, args.root)
    frame = load_frame(args.corpus)
    limited = frame.iloc[: args.limit] if args.limit is not None else frame
    return {"run_dir": str(directory), "totals": totals(directory, limited)}


def append_bench(path: Path, command: str, result: dict) -> dict:
    """bench file = every invocation's run (in order) + the latest cumulative totals."""
    old = json.loads(path.read_text()) if path.is_file() else {"runs": []}
    record = {
        "command": command,
        "run_dir": result["run_dir"],
        "runs": [*old["runs"], {"command": command} | result["run"]],
        "totals": result["totals"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, default=None, help="first N paragraphs of the order")
        p.add_argument("--corpus", type=Path, default=CORPUS)
        p.add_argument("--prompt", type=Path, default=PROMPT)
        p.add_argument("--build", default=BUILD)
        p.add_argument("--root", type=Path, default=ROOT)
    run = sub.choices["run"]
    run.add_argument("--url", default=URL)
    run.add_argument("--concurrency", type=int, default=CONCURRENCY)
    run.add_argument("--flush-every", type=int, default=FLUSH_EVERY)
    run.add_argument("--note", required=True, help='power mode, e.g. "AC power, Best performance"')
    run.add_argument("--bench", type=Path, default=BENCH)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    args.started_utc = datetime.now(UTC).isoformat(timespec="seconds")
    command = " ".join(["uv run python -m filinglens.app.batch_tag", *map(shlex.quote, argv)])

    if args.command == "status":
        print(json.dumps(cmd_status(args), indent=2))
        return
    result, code = cmd_run(args)
    name = "batch_tag_pilot.json" if args.limit is not None else "batch_tag.json"
    print(json.dumps(append_bench(args.bench / name, command, result), indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
