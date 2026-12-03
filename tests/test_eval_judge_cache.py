"""Record / replay cache for the RAGAS judge (FL-M7 T8). No network: the judge is a mock."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from filinglens.eval.judge_cache import (
    CacheMiss,
    CachingTransport,
    JudgeCache,
    VectorCache,
    body_hash,
    decode_vector,
    encode_vector,
    read_entries,
)

URL = "http://judge.test/v1/chat/completions"
EXTRA = {"chat_template_kwargs": {"enable_thinking": False}, "seed": 0}


def fake_judge():
    """A MockTransport that answers each chat request with a numbered reply; records what it got."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        reply = {"choices": [{"message": {"content": f"reply {len(seen)}"}}], "n": len(seen)}
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handler), seen


def no_judge():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("replay must not reach the judge")

    return httpx.MockTransport(handler)


async def post(transport: httpx.AsyncBaseTransport, body: dict | str) -> httpx.Response:
    content = body if isinstance(body, str) else json.dumps(body)
    async with httpx.AsyncClient(transport=transport) as client:
        return await client.post(URL, content=content, headers={"content-type": "application/json"})


def run(coro):
    return asyncio.run(coro)


MSG = {"model": "judge", "messages": [{"role": "user", "content": "Is the claim supported?"}]}


def test_record_then_replay_serves_the_same_reply_without_the_judge(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, seen = fake_judge()
    rec = JudgeCache(path, "record")
    first = run(post(CachingTransport(rec, inner, EXTRA), MSG)).json()
    assert len(seen) == 1 and rec.stats["stored"] == 1
    rep = JudgeCache(path, "replay")
    again = run(post(CachingTransport(rep, no_judge(), EXTRA), MSG)).json()
    assert again == first and rep.stats["hits"] == 1


def test_identical_requests_get_their_own_replies_in_order(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, seen = fake_judge()
    rec = JudgeCache(path, "record")
    t = CachingTransport(rec, inner, EXTRA)
    recorded = [run(post(t, MSG)).json()["n"] for _ in range(3)]
    assert recorded == [1, 2, 3] and len(seen) == 3
    h = body_hash(MSG | EXTRA)
    assert sorted(read_entries(path)) == [f"{h}#0", f"{h}#1", f"{h}#2"]
    rep = CachingTransport(JudgeCache(path, "replay"), no_judge(), EXTRA)
    assert [run(post(rep, MSG)).json()["n"] for _ in range(3)] == [1, 2, 3]


def test_replay_miss_raises(tmp_path):
    t = CachingTransport(JudgeCache(tmp_path / "judge.jsonl", "replay"), no_judge(), EXTRA)
    with pytest.raises(CacheMiss):
        run(post(t, MSG))
    assert t.cache.stats["misses"] == 1


def test_key_ignores_key_order_and_whitespace_but_not_content(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, seen = fake_judge()
    run(post(CachingTransport(JudgeCache(path, "record"), inner, EXTRA), MSG))
    reordered = json.dumps({"messages": MSG["messages"], "model": "judge"}, indent=4)
    rep = CachingTransport(JudgeCache(path, "replay"), no_judge(), EXTRA)
    assert run(post(rep, reordered)).json()["n"] == 1
    changed = MSG | {"messages": [{"role": "user", "content": "Is the claim supported!"}]}
    with pytest.raises(CacheMiss):
        run(post(CachingTransport(JudgeCache(path, "replay"), no_judge(), EXTRA), changed))


def test_judge_settings_are_sent_and_are_part_of_the_key(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, seen = fake_judge()
    run(post(CachingTransport(JudgeCache(path, "record"), inner, EXTRA), MSG))
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False} and seen[0]["seed"] == 0
    other = CachingTransport(JudgeCache(path, "replay"), no_judge(), {"seed": 1})
    with pytest.raises(CacheMiss):
        run(post(other, MSG))


def test_errors_are_passed_on_not_stored_and_use_no_index(tmp_path):
    path = tmp_path / "judge.jsonl"
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"ok": calls["n"]})

    rec = JudgeCache(path, "record")
    t = CachingTransport(rec, httpx.MockTransport(flaky), EXTRA)
    assert run(post(t, MSG)).status_code == 503
    assert run(post(t, MSG)).json() == {"ok": 2}  # the retry
    h = body_hash(MSG | EXTRA)
    assert list(read_entries(path)) == [f"{h}#0"] and rec.stats["http_errors"] == 1


def test_a_second_recording_run_resumes_from_the_file(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, seen = fake_judge()
    run(post(CachingTransport(JudgeCache(path, "record"), inner, EXTRA), MSG))
    t = CachingTransport(JudgeCache(path, "record"), inner, EXTRA)
    assert run(post(t, MSG)).json()["n"] == 1  # served from the file
    assert run(post(t, MSG)).json()["n"] == 2  # a second ask is new
    assert len(seen) == 2


def test_non_chat_paths_get_no_judge_settings(tmp_path):
    inner, seen = fake_judge()
    t = CachingTransport(JudgeCache(tmp_path / "j.jsonl", "record"), inner, EXTRA)

    async def go():
        async with httpx.AsyncClient(transport=t) as client:
            return await client.post("http://judge.test/v1/embeddings", json={"input": "x"})

    run(go())
    assert seen == [{"input": "x"}]


def test_compact_sorts_and_deduplicates(tmp_path):
    path = tmp_path / "judge.jsonl"
    lines = [{"key": "b#0", "value": {"v": 2}}, {"key": "a#0", "value": {"v": 1}}]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines + lines[:1]))
    cache = JudgeCache(path, "replay")
    cache.compact()
    assert [json.loads(x)["key"] for x in path.read_text().splitlines()] == ["a#0", "b#0"]


def test_bad_mode_is_refused(tmp_path):
    with pytest.raises(ValueError):
        JudgeCache(tmp_path / "j.jsonl", "live")


def test_vectors_round_trip_and_record_returns_the_stored_bits(tmp_path):
    path = tmp_path / "vectors.jsonl"
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return [[0.1 * (i + 1), 1 / 3, -2.5] for i, _ in enumerate(texts)]

    rec = VectorCache(path, "record", embed)
    got = rec.vectors(["q1", "q2", "q1"])
    assert calls == [["q1", "q2"]]  # each new text embedded once
    assert got[0] == got[2] and got[1][1] == decode_vector(encode_vector([1 / 3]))[0]
    rep = VectorCache(path, "replay", None)
    assert rep.vectors(["q2", "q1"]) == [got[1], got[0]]
    with pytest.raises(CacheMiss):
        rep.vectors(["q3"])


def test_record_mode_needs_an_embedder(tmp_path):
    with pytest.raises(ValueError):
        VectorCache(tmp_path / "v.jsonl", "record", None)


def test_through_the_real_openai_client(tmp_path):
    openai = pytest.importorskip("openai")
    path = tmp_path / "judge.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "supported"},
                    }
                ],
            },
        )

    async def ask(transport):
        client = openai.AsyncOpenAI(
            base_url="http://judge.test/v1",
            api_key="unused",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=transport),
        )
        out = await client.chat.completions.create(model="judge", messages=MSG["messages"])
        await client.close()
        return out.choices[0].message.content

    rec = CachingTransport(JudgeCache(path, "record"), httpx.MockTransport(handler), EXTRA)
    assert run(ask(rec)) == "supported"
    rep = CachingTransport(JudgeCache(path, "replay"), no_judge(), EXTRA)
    assert run(ask(rep)) == "supported"


def test_prune_keeps_only_what_the_run_served(tmp_path):
    path = tmp_path / "judge.jsonl"
    inner, _ = fake_judge()
    first = CachingTransport(JudgeCache(path, "record"), inner, EXTRA)
    for _ in range(3):
        run(post(first, MSG))
    other = MSG | {"messages": [{"role": "user", "content": "Another claim?"}]}
    run(post(first, other))
    second = JudgeCache(path, "record")  # a later run asks MSG once and nothing else
    run(post(CachingTransport(second, no_judge(), EXTRA), MSG))
    second.compact(prune=True)
    assert list(read_entries(path)) == [f"{body_hash(MSG | EXTRA)}#0"]
    vec = tmp_path / "v.jsonl"
    VectorCache(vec, "record", lambda ts: [[1.0]] * len(ts)).vectors(["a", "b"])
    later = VectorCache(vec, "record", lambda ts: [[2.0]] * len(ts))
    later.vectors(["b"])
    later.compact(prune=True)
    assert list(read_entries(vec)) == [VectorCache.key("b")]
