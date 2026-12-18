"""Per-client rate limit for the public API: a sliding-window log (FL-M9 T5, spec M9.4).

HAND-WRITTEN PIECE (FL-M9): the bodies of `__init__` (validation), `check` and `_evict_if_full`
and the tests in tests/test_api_ratelimit.py were written by the author; the skeleton, this
docstring and the TODOs they replaced were Claude's.

Behaviour (the contract the tests check):
- At most `limit` requests are ALLOWED per key in any window of `window_s` seconds.
- A request allowed at time t counts against its key during [t, t + window_s): at exactly
  t + window_s it no longer counts.
- A DENIED request is not recorded, so a client that keeps retrying while blocked does not
  extend its own block.
- `retry_after_s` of a denied request = when the oldest counted request stops counting, minus now
  (so retrying after that many seconds is allowed); 0.0 for an allowed request.
- `remaining` = how many more requests the key may make right now (after this one, if allowed).
- At most `max_keys` keys are kept. When a NEW key arrives and the table is full, the key that was
  checked least recently is forgotten (it starts again with an empty window if it comes back).
- Time comes from `clock` (seconds, monotonic), so tests can move it by hand.

Thread safety: FastAPI runs sync routes in a thread pool; one lock serializes `check`.

Usage (T7 wires it into the app):
    limiter = SlidingWindowLimiter(limit=10, window_s=60.0)
    decision = limiter.check(client_ip)
    if not decision.allowed:
        -> 429 with header Retry-After: ceil(decision.retry_after_s)
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    retry_after_s: float


class SlidingWindowLimiter:
    def __init__(
        self,
        limit: int,
        window_s: float,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Validate before assigning anything, so a bad limiter is never half-built.
        # limit 0 would deny every request forever; window_s 0 would let nothing count;
        # max_keys 0 would leave nowhere to store even one client.
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if window_s <= 0:
            raise ValueError(f"window_s must be > 0, got {window_s}")
        if max_keys < 1:
            raise ValueError(f"max_keys must be >= 1, got {max_keys}")
        self.limit = limit
        self.window_s = window_s
        self.max_keys = max_keys
        self.clock = clock
        # key -> timestamps of its ALLOWED requests still inside the window, oldest first.
        # OrderedDict order = recency of the last check (oldest checked first).
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """How many keys are currently tracked (for tests and the /health payload)."""
        return len(self._hits)

    def check(self, key: str) -> Decision:
        """Decide one request for `key`, and record it if allowed.

        Each timestamp is appended once and popped once, so a check is amortized O(1).
        Memory is O(limit) per key, O(max_keys * limit) in total.
        """
        with self._lock:
            now = self.clock()  # one reading, used by every step below

            hits = self._hits.get(key)
            if hits is None:
                self._evict_if_full()
                hits = deque()
                self._hits[key] = hits  # new key goes at the end = most recent
            else:
                self._hits.move_to_end(key)

            # A hit at t counts during [t, t + window_s): drop it once t + window_s <= now.
            while hits and hits[0] + self.window_s <= now:
                hits.popleft()

            if len(hits) < self.limit:
                hits.append(now)
                return Decision(
                    allowed=True,
                    remaining=self.limit - len(hits),
                    retry_after_s=0.0,
                )

            # Denied: not recorded. The oldest remaining hit expires in the future.
            return Decision(
                allowed=False,
                remaining=0,
                retry_after_s=hits[0] + self.window_s - now,
            )

    def _evict_if_full(self) -> None:
        """Make room for one new key: if the table holds max_keys keys, forget the least
        recently checked one. Called with the lock held."""
        if len(self._hits) >= self.max_keys:
            self._hits.popitem(last=False)
