"""Record / replay cache for the RAGAS judge and its embeddings (FL-M7 T8, decision M7-2).

The CI gate re-runs RAGAS with no model, so every judge reply and every embedding the local run
used is committed and served again from these files:

* `JudgeCache` + `CachingTransport`: the judge is reached through an OpenAI client whose httpx
  transport is a `CachingTransport`. Each request body (after the judge settings in `extra_body`
  are merged in) is canonicalized (sorted keys, no whitespace) and hashed; the reply is stored
  under `<sha256>#<k>`, where k counts identical requests (AnswerRelevancy asks the same question
  several times, and each ask needs its own reply).
  - record: a stored reply is served; otherwise the request goes to the judge, and a 200 reply is
    stored (appended at once, so a crashed run resumes) and served from the stored copy.
  - replay: a stored reply is served; anything else raises `CacheMiss` (the gate fails).
  An occurrence index is taken only when a reply is served, so a failed call that the OpenAI
  client retries does not use up an index. Identical requests in flight together may be stored
  in completion order and replayed in request order: the same replies either way, and the
  metrics that send identical requests average over them.
* `VectorCache`: text -> float32 vector (base64), keyed by the text's sha256. The recording run
  returns the decoded stored copy, so record and replay see the same bits.

Files are JSON lines; `compact()` rewrites one sorted by key, so the committed file is stable;
`compact(prune=True)` after a full recording run also drops entries that run did not serve.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
import numpy as np

MODES = ("record", "replay")


class CacheMiss(RuntimeError):
    """A replay asked for something the recording run never stored."""


def canonical(body: dict) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def body_hash(body: dict) -> str:
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def read_entries(path: Path) -> dict[str, object]:
    entries: dict[str, object] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                entries[row["key"]] = row["value"]
    return entries


def write_sorted(path: Path, entries: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"key": k, "value": entries[k]} for k in sorted(entries)]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


class _Store:
    def __init__(self, path: Path, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.path, self.mode = Path(path), mode
        self.entries = read_entries(self.path)
        self.stats: Counter[str] = Counter()

    def _append(self, key: str, value: object) -> None:
        self.entries[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        self.stats["stored"] += 1

    def used(self, key: str) -> bool:
        raise NotImplementedError

    def compact(self, prune: bool = False) -> None:
        """Rewrite the file sorted by key (also drops lines a crashed run duplicated). With
        prune, keep only what this run served: after a full recording run, the file then holds
        exactly what a replay of the same samples asks for."""
        if prune:
            self.entries = {k: v for k, v in self.entries.items() if self.used(k)}
        write_sorted(self.path, self.entries)


class JudgeCache(_Store):
    """Judge replies keyed by request hash + occurrence."""

    def __init__(self, path: Path, mode: str) -> None:
        super().__init__(path, mode)
        self.served: Counter[str] = Counter()  # occurrences served this run, per request hash

    def used(self, key: str) -> bool:
        h, k = key.rsplit("#", 1)
        return int(k) < self.served[h]

    def take(self, h: str) -> dict | None:
        """The next stored reply for this request hash (and count it as served), or None."""
        key = f"{h}#{self.served[h]}"
        if key in self.entries:
            self.served[h] += 1
            self.stats["hits"] += 1
            return self.entries[key]  # type: ignore[return-value]
        return None

    def put(self, h: str, reply: dict) -> dict:
        """Store a new reply under the next free index for this hash (and count it as served)."""
        k = 0
        while f"{h}#{k}" in self.entries:
            k += 1
        self._append(f"{h}#{k}", reply)
        self.served[h] += 1
        return reply


class CachingTransport(httpx.AsyncBaseTransport):
    """An httpx transport for the judge's OpenAI client: record or replay through a JudgeCache."""

    def __init__(
        self,
        cache: JudgeCache,
        inner: httpx.AsyncBaseTransport | None = None,
        extra_body: dict | None = None,
    ) -> None:
        self.cache = cache
        self.inner = inner if inner is not None else httpx.AsyncHTTPTransport()
        self.extra_body = extra_body or {}

    def prepared(self, request: httpx.Request, raw: bytes) -> dict:
        body = json.loads(raw) if raw else {}
        if self.extra_body and request.url.path.endswith("/chat/completions"):
            body = body | self.extra_body
        return body

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raw = await request.aread()
        body = self.prepared(request, raw)
        h = body_hash(body)
        stored = self.cache.take(h)
        if stored is not None:
            return httpx.Response(200, json=stored, request=request)
        if self.cache.mode == "replay":
            self.cache.stats["misses"] += 1
            raise CacheMiss(f"no cached judge reply for {request.url.path} request {h[:16]}")
        headers = [
            (k, v)
            for k, v in request.headers.multi_items()
            if k.lower() not in ("content-length", "transfer-encoding")
        ]
        forward = httpx.Request(
            request.method, request.url, headers=headers, content=canonical(body).encode("utf-8")
        )
        response = await self.inner.handle_async_request(forward)
        content = await response.aread()
        await response.aclose()
        if response.status_code != 200:
            self.cache.stats["http_errors"] += 1
            kind = {"content-type": response.headers.get("content-type", "application/json")}
            status = response.status_code
            return httpx.Response(status, content=content, headers=kind, request=request)
        reply = self.cache.put(h, json.loads(content))
        return httpx.Response(200, json=reply, request=request)

    async def aclose(self) -> None:
        await self.inner.aclose()


def encode_vector(v: Sequence[float]) -> str:
    return base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode("ascii")


def decode_vector(s: str) -> list[float]:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").astype(float).tolist()


class VectorCache(_Store):
    """Embeddings keyed by the text's sha256; `embed` computes them in record mode only."""

    def __init__(
        self, path: Path, mode: str, embed: Callable[[list[str]], Sequence[Sequence[float]]] | None
    ) -> None:
        super().__init__(path, mode)
        if mode == "record" and embed is None:
            raise ValueError("record mode needs an embed function")
        self.embed = embed
        self.served: set[str] = set()

    def used(self, key: str) -> bool:
        return key in self.served

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def vectors(self, texts: list[str]) -> list[list[float]]:
        keys = [self.key(t) for t in texts]
        self.served.update(keys)
        new = (t for t, k in zip(texts, keys, strict=True) if k not in self.entries)
        todo = list(dict.fromkeys(new))
        if todo:
            if self.mode == "replay":
                self.stats["misses"] += len(todo)
                raise CacheMiss(f"{len(todo)} text(s) have no cached embedding")
            for t, v in zip(todo, self.embed(todo), strict=True):  # type: ignore[misc]
                self._append(self.key(t), encode_vector(v))
        self.stats["hits"] += len(texts) - len(todo)
        return [decode_vector(self.entries[k]) for k in keys]  # type: ignore[arg-type]
