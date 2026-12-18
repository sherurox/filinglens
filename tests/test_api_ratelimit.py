"""Sliding-window rate limiter (FL-M9 T5).

Written by the author; the FakeClock, the test names and the example test come from the skeleton.
Time is a FakeClock moved by hand (never time.sleep), so the tests are instant and exact.
"""

import pytest

from filinglens.api.ratelimit import Decision, SlidingWindowLimiter


class FakeClock:
    """A clock the test moves by hand: limiter = SlidingWindowLimiter(..., clock=clock)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_allows_up_to_the_limit_then_denies():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=3, window_s=60.0, clock=clock)

    assert limiter.check("k") == Decision(allowed=True, remaining=2, retry_after_s=0.0)
    assert limiter.check("k") == Decision(allowed=True, remaining=1, retry_after_s=0.0)
    assert limiter.check("k") == Decision(allowed=True, remaining=0, retry_after_s=0.0)
    # All three hits share one instant, so the oldest expires exactly 60 s from now.
    assert limiter.check("k") == Decision(allowed=False, remaining=0, retry_after_s=60.0)


def test_retry_after_points_at_when_the_oldest_hit_expires():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=2, window_s=60.0, clock=clock)

    assert limiter.check("k").allowed  # t=0
    clock.advance(10)
    assert limiter.check("k").allowed  # t=10

    clock.advance(10)  # t=20
    denied = limiter.check("k")
    assert not denied.allowed
    assert denied.retry_after_s == 40.0  # the t=0 hit expires at t=60

    clock.advance(denied.retry_after_s)  # a client that obeys Retry-After gets through
    assert limiter.check("k").allowed


def test_a_hit_stops_counting_exactly_window_s_later():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=1, window_s=60.0, clock=clock)

    assert limiter.check("k").allowed  # t=0
    clock.advance(59.999)
    assert not limiter.check("k").allowed
    clock.now = 1060.0  # exactly t=60, set directly to avoid float drift
    assert limiter.check("k").allowed


def test_denied_requests_do_not_extend_the_block():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=1, window_s=60.0, clock=clock)

    assert limiter.check("k").allowed  # t=0
    for _ in range(5):  # t=10, 20, 30, 40, 50
        clock.advance(10)
        assert not limiter.check("k").allowed

    clock.advance(10)  # t=60: only the t=0 hit ever counted
    assert limiter.check("k").allowed


def test_keys_are_independent():
    limiter = SlidingWindowLimiter(limit=1, window_s=60.0, clock=FakeClock())

    assert limiter.check("a").allowed
    assert not limiter.check("a").allowed
    assert limiter.check("b").allowed


def test_least_recently_checked_key_is_evicted_when_full():
    limiter = SlidingWindowLimiter(limit=1, window_s=60.0, max_keys=2, clock=FakeClock())

    assert limiter.check("a").allowed
    assert limiter.check("b").allowed
    assert len(limiter) == 2

    assert not limiter.check("a").allowed  # "a" is now the most recently checked

    assert limiter.check("c").allowed  # new key, table full: evicts "b", not "a"
    assert len(limiter) == 2

    assert not limiter.check("a").allowed  # its hit survived
    assert limiter.check("b").allowed  # forgotten, so it starts with an empty window


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"limit": 0, "window_s": 60.0}, "limit"),
        ({"limit": 1, "window_s": 0}, "window_s"),
        ({"limit": 1, "window_s": -5.0}, "window_s"),
        ({"limit": 1, "window_s": 60.0, "max_keys": 0}, "max_keys"),
    ],
)
def test_invalid_arguments_are_refused(kwargs, name):
    with pytest.raises(ValueError, match=name):
        SlidingWindowLimiter(**kwargs)


def test_example_a_new_limiter_tracks_no_keys():
    # Given as an example of the style (keep it): build with the FakeClock, assert one fact.
    limiter = SlidingWindowLimiter(limit=1, window_s=1.0, clock=FakeClock())
    assert len(limiter) == 0
