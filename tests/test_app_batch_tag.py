"""Batch risk tagging: keys, shards, resume, idempotence and counts (FL-M9 T2).

A fake server stands in for vLLM, so these run without a GPU. A paragraph whose text contains
BROKEN gets a non-JSON answer, FAIL500 an HTTP 500, and every other one a valid not_a_risk answer.
"""

import asyncio
import json
import re
from collections import Counter

import pandas as pd
import pytest

from filinglens.app import batch_tag
from filinglens.app.batch_tag import (
    RunLock,
    ShardWriter,
    check_manifest,
    done_keys,
    latest_by_key,
    load_frame,
    para_key,
    read_records,
    request_body,
    run_dir,
    run_tasks,
    task_batches,
    totals,
)

VALID = json.dumps({"rationale": "r", "category": "not_a_risk", "severity": None,
                    "first_seen_year": None, "unsure": False})  # fmt: skip
WORDS = "supply chain disruption could affect our ability to deliver products to customers"


def para(cik, year, i, text=WORDS):
    return {"para_id": f"{cik}-{year}:{i}", "cik": cik, "ticker": f"T{cik}", "sector": "retail",
            "report_date": f"{year}-12-31", "period_year": year, "accession": f"{cik}-{year}",
            "para_index": i, "heading": "Risks", "text": f"{text} {i}", "n_words": 14}  # fmt: skip


def corpus(tmp_path, rows):
    path = tmp_path / "risk_paragraphs.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def small(tmp_path, extra=()):
    rows = [para(c, y, i) for c in (2, 1) for y in (2019, 2020) for i in range(3)]
    return load_frame(corpus(tmp_path, [*rows, *extra]))


class FakeServer:
    def __init__(self, crash_after=None):
        self.bodies, self.crash_after = [], crash_after

    async def post(self, body):
        if self.crash_after is not None and len(self.bodies) >= self.crash_after:
            raise Crash
        self.bodies.append(body)
        user = body["messages"][-1]["content"]
        if "BROKEN" in user:
            return 200, completion("not json at all")
        if "FAIL500" in user:
            return 500, {"error": "boom"}
        return 200, completion(VALID)


class Crash(BaseException):  # not an Exception: tag_one must not swallow it, like a real crash
    pass


def completion(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}  # fmt: skip


def run_once(directory, frame, server, limit=None, flush_every=2, concurrency=2):
    stats = Counter()
    writer = ShardWriter(directory, flush_every)
    batches = task_batches(frame, done_keys(directory), limit)
    asyncio.run(run_tasks(batches, server.post, "SYSTEM", writer, stats, concurrency))
    return stats


def test_para_key_depends_on_id_and_text_and_run_dir_on_prompt(tmp_path):
    assert para_key("a", "x") == para_key("a", "x") != para_key("a", "y") != para_key("b", "x")
    assert run_dir("gptq-w4a16", "p1", tmp_path) != run_dir("gptq-w4a16", "p2", tmp_path)
    assert run_dir("gptq-w4a16", "p1", tmp_path).name.startswith("gptq-w4a16-")


def test_order_is_fixed_and_task_no_follows_it(tmp_path):
    frame = small(tmp_path)
    assert list(frame["cik"]) == [1] * 6 + [2] * 6  # sorted by cik, then year, filing, index
    assert list(frame["task_no"]) == list(range(1, 13))
    assert frame["key"].is_unique


def test_request_is_the_served_students_with_earlier_year_candidates(tmp_path):
    frame = small(tmp_path)
    [first, *_] = list(task_batches(frame, set(), None))
    task_2020 = next(t for t in first if t["period_year"] == 2020)
    body = request_body(task_2020, "SYSTEM")
    assert body["model"] == "gptq-w4a16" and body["temperature"] == 0.0 and body["seed"] == 0
    assert body["max_tokens"] == 400 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"]["json_schema"]["schema"]["required"][0] == "rationale"
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert "- 2019 (" in body["messages"][1]["content"]  # an earlier-year candidate is shown
    assert "logprobs" not in body


def test_second_run_sends_nothing(tmp_path):
    frame, directory = small(tmp_path), tmp_path / "run"
    first = FakeServer()
    stats = run_once(directory, frame, first)
    assert stats["sent"] == stats["ok"] == stats["valid"] == 12 and len(first.bodies) == 12
    again = FakeServer()
    assert run_once(directory, frame, again)["sent"] == 0 and again.bodies == []
    t = totals(directory, frame)
    assert t["done"] == t["valid"] == t["unique_keys"] == 12 and t["not_sent"] == 0


def test_crash_flushes_what_finished_and_the_rerun_completes_without_duplicates(tmp_path):
    frame, directory = small(tmp_path), tmp_path / "run"
    with pytest.raises(Crash):  # flush_every is large: only run_tasks' finally writes
        run_once(directory, frame, FakeServer(crash_after=5), flush_every=1000, concurrency=1)
    assert len(read_records(directory)) == 5
    rest = FakeServer()
    run_once(directory, frame, rest)
    assert len(rest.bodies) == 7  # only what was missing
    records = read_records(directory)
    assert len(records) == 12 and Counter(r["key"] for r in records).most_common(1)[0][1] == 1


def test_limit_is_a_prefix_of_the_order_and_a_rerun_completes_it(tmp_path):
    frame, directory = small(tmp_path), tmp_path / "run"
    with pytest.raises(Crash):
        run_once(directory, frame, FakeServer(crash_after=3), limit=8, flush_every=1000,
                 concurrency=1)  # fmt: skip
    run_once(directory, frame, FakeServer(), limit=8)
    assert totals(directory, frame.iloc[:8])["done"] == 8
    assert totals(directory, frame)["not_sent"] == 4  # the rest of the corpus is untouched


def test_invalid_json_is_a_result_not_retried(tmp_path):
    frame = small(tmp_path, extra=[para(3, 2019, 0, text="BROKEN")])
    directory = tmp_path / "run"
    stats = run_once(directory, frame, FakeServer())
    assert stats["invalid"] == stats["invalid_json"] == 1 and stats["failed"] == 0
    [bad] = [r for r in read_records(directory) if not r["valid"]]
    assert bad["json_valid"] is False and bad["raw"] == "not json at all"
    assert bad["problems"][0].startswith("invalid JSON")
    assert run_once(directory, frame, FakeServer())["sent"] == 0  # done: not sent again
    t = totals(directory, frame)
    assert t["invalid"] == t["invalid_json"] == 1 and t["valid"] == 12


def test_failed_request_is_retried_by_the_next_run(tmp_path):
    frame = small(tmp_path, extra=[para(3, 2019, 0, text="FAIL500")])
    directory = tmp_path / "run"
    stats = run_once(directory, frame, FakeServer())
    assert stats["failed"] == stats["failed:HTTP 500"] == 1
    assert totals(directory, frame)["failed_pending"] == 1
    retry = FakeServer()
    assert run_once(directory, frame, retry)["sent"] == 1  # the failed one only (it fails again)


def test_latest_by_key_prefers_a_success():
    ok, bad = {"key": "k", "error": None}, {"key": "k", "error": "HTTP 500"}
    assert latest_by_key([ok, bad])["k"] is ok and latest_by_key([bad, ok])["k"] is ok
    assert latest_by_key([bad])["k"] is bad


def test_writer_numbers_shards_on_and_ignores_a_leftover_tmp(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "part-00007.jsonl.tmp").write_text('{"key": "half-writ')  # a crash mid-write
    w = ShardWriter(directory, flush_every=2)
    for k in "abc":
        w.add({"key": k, "error": None})
    w.flush()
    assert [p.name for p in batch_tag.shard_paths(directory)] == ["part-00001.jsonl",
                                                                  "part-00002.jsonl"]  # fmt: skip
    assert ShardWriter(directory).next_no == 3 and w.written == 3
    assert done_keys(directory) == {"a", "b", "c"}


def test_manifest_refuses_a_different_setup(tmp_path):
    directory = tmp_path / "run"
    check_manifest(directory, {"build": "gptq-w4a16", "corpus_sha256": "aa"})
    check_manifest(directory, {"build": "gptq-w4a16", "corpus_sha256": "aa"})  # same: fine
    with pytest.raises(SystemExit, match="corpus_sha256"):
        check_manifest(directory, {"build": "gptq-w4a16", "corpus_sha256": "bb"})


def test_second_runner_is_refused(tmp_path):
    with RunLock(tmp_path), pytest.raises(SystemExit, match="another batch_tag run"):
        with RunLock(tmp_path):
            pass
    with RunLock(tmp_path):  # released after the first one exits
        pass


def test_load_frame_refuses_duplicates_and_years_past_the_schema(tmp_path):
    with pytest.raises(SystemExit, match="duplicate para_id"):
        load_frame(corpus(tmp_path, [para(1, 2019, 0), para(1, 2019, 0)]))
    with pytest.raises(SystemExit, match="after 2025"):
        load_frame(corpus(tmp_path, [para(1, 2026, 0)]))


def test_bench_appends_runs_and_keeps_latest_totals(tmp_path):
    path = tmp_path / "b.json"
    batch_tag.append_bench(path, "c1", {"run_dir": "d", "run": {"n": 1}, "totals": {"done": 1}})
    rec = batch_tag.append_bench(path, "c2", {"run_dir": "d", "run": {"n": 2},
                                              "totals": {"done": 2}})  # fmt: skip
    assert [r["n"] for r in rec["runs"]] == [1, 2] and rec["totals"] == {"done": 2}
    assert re.search(r'"command": "c2"', path.read_text())
