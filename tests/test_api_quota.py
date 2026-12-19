"""The global daily Gemini cap in Postgres (FL-M9 T7).

Unit tests use a fake pool. The database tests (compose Postgres, `api` group for psycopg_pool,
skipped otherwise) check the real statement: the count stops at the cap, a new day starts again,
and concurrent callers never pass the cap.
"""

import threading
from contextlib import contextmanager
from datetime import datetime

import pytest

from filinglens.api.quota import (
    PACIFIC,
    CapReached,
    CapUnavailable,
    PgDailyCap,
    pacific_day,
    seconds_to_pacific_midnight,
)

# ---------------------------------------------------------------- with a fake pool


class FakeCon:
    def __init__(self, rows, log):
        self.rows, self.log = rows, log

    def execute(self, sql, params=None):
        self.log.append(sql.split()[0])
        self._row = self.rows.pop(0) if sql.startswith("INSERT") else None
        return self

    def fetchone(self):
        return self._row


class FakePool:
    def __init__(self, rows=(), fail=None):
        self.rows, self.fail, self.log = list(rows), fail, []

    @contextmanager
    def connection(self):
        if self.fail:
            raise self.fail
        yield FakeCon(self.rows, self.log)


def test_take_returns_the_new_count_and_creates_the_table_once():
    pool = FakePool(rows=[(1,), (2,)])
    cap = PgDailyCap(pool, cap=5, today=lambda: "2026-12-19")
    assert (cap.take(), cap.take()) == (1, 2)
    assert pool.log == ["CREATE", "INSERT", "INSERT"]  # the DDL runs once per process


def test_no_row_back_means_the_cap_is_reached():
    cap = PgDailyCap(FakePool(rows=[None]), cap=5, today=lambda: "2026-12-19")
    with pytest.raises(CapReached, match="daily cap of 5 answers reached for 2026-12-19"):
        cap.take()


def test_any_database_failure_refuses_the_call():
    for error in (ConnectionError("down"), TimeoutError("pool timeout"), RuntimeError("bug")):
        cap = PgDailyCap(FakePool(fail=error), cap=5)
        with pytest.raises(CapUnavailable, match=type(error).__name__):
            cap.take()


def test_cap_must_be_positive():
    with pytest.raises(ValueError, match="GEMINI_DAILY_CAP must be >= 1"):
        PgDailyCap(FakePool(), cap=0)


def test_the_day_and_retry_after_follow_pacific_midnight():
    late = datetime(2026, 12, 18, 23, 59, 30, tzinfo=PACIFIC)
    assert pacific_day(late) == "2026-12-18"
    assert seconds_to_pacific_midnight(late) == 30
    utc_next_day = datetime.fromisoformat("2026-12-19T07:59:59+00:00")  # 23:59:59 in Los Angeles
    assert pacific_day(utc_next_day) == "2026-12-18"
    assert seconds_to_pacific_midnight(utc_next_day) == 1
    noon = datetime(2026, 12, 18, 12, 0, 0, 500_000, tzinfo=PACIFIC)
    assert seconds_to_pacific_midnight(noon) == 12 * 3600  # rounded up, never 0


# ---------------------------------------------------------------- with the compose Postgres


@pytest.fixture
def pool():
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    from filinglens.api.app import make_pool
    from filinglens.api.hardening import Settings
    from filinglens.serve.cost_meter import pg_conninfo

    try:
        info = pg_conninfo()
        with psycopg.connect(info, connect_timeout=3):
            pass
    except (SystemExit, psycopg.OperationalError) as error:
        pytest.skip(f"Postgres not reachable: {error}")
    pool = make_pool(Settings(pool_max=8), conninfo=info, configure=lambda con: None)
    pool.open(wait=True, timeout=10)
    days = []  # test days far in the future, removed afterwards
    yield pool, days
    with pool.connection() as con:
        con.execute("DELETE FROM api.gemini_daily WHERE day = ANY(%s::date[])", (days,))
    pool.close()


def test_the_real_counter_stops_at_the_cap_and_restarts_next_day(pool):
    pool, days = pool
    days += ["2099-01-01", "2099-01-02"]
    day = {"value": "2099-01-01"}
    cap = PgDailyCap(pool, cap=3, today=lambda: day["value"])
    assert [cap.take() for _ in range(3)] == [1, 2, 3]
    with pytest.raises(CapReached):
        cap.take()
    assert cap.used() == 3  # the refused call wasn't counted
    day["value"] = "2099-01-02"
    assert cap.used() == 0 and cap.take() == 1


def test_concurrent_callers_never_pass_the_cap(pool):
    pool, days = pool
    days.append("2099-01-03")
    cap = PgDailyCap(pool, cap=7, today=lambda: "2099-01-03")
    results, start = [], threading.Barrier(20)

    def call():
        start.wait()  # all 20 threads take at once
        try:
            results.append(cap.take())
        except CapReached:
            results.append("refused")

    threads = [threading.Thread(target=call) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    granted = sorted(r for r in results if r != "refused")
    assert granted == list(range(1, 8))  # each count handed out exactly once
    assert results.count("refused") == 13 and cap.used() == 7
