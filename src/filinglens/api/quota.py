"""Global daily cap on the public API's Gemini calls, kept in Postgres (FL-M9 T7, spec M9.4).

The public /answer route calls Gemini's free tier. Its quota is per API key (developers report
500 requests a day for Flash-Lite), shared by every visitor and by the author's own runs, so the
API caps itself well below it: at most GEMINI_DAILY_CAP answers per Pacific-time day (the day
Gemini's free-tier quota resets on), whatever the number of processes or restarts.

- One row per day in api.gemini_daily. Taking a call is ONE statement:
      INSERT ... VALUES (day, 1) ON CONFLICT (day) DO UPDATE SET used = used + 1
      WHERE used < cap RETURNING used
  The first call of a day inserts the row; later calls lock it and add one while under the cap.
  Concurrent callers queue on the row lock, and each re-checks `used < cap` on the latest value,
  so the count can't pass the cap. No row back = the cap is reached.
- Counted BEFORE the Gemini call, and never given back: a call that then fails at Gemini may
  have reached it, so the cap stays conservative (as FL-M8's demo script counted).
- Fails closed: if the database can't be reached or the statement fails, the call is refused
  (CapUnavailable) instead of going to Gemini uncounted.
In a process, the file-based serve.backends.DailyQuota still guards GeminiBackend as before
(per process; it resets with the container's /tmp): a second, independent limit.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
DDL = """
CREATE SCHEMA IF NOT EXISTS api;
CREATE TABLE IF NOT EXISTS api.gemini_daily (
    day date PRIMARY KEY,
    used integer NOT NULL CHECK (used >= 0)
);
COMMENT ON TABLE api.gemini_daily IS 'Gemini calls taken by the public API per Pacific day';
"""
TAKE = (
    "INSERT INTO api.gemini_daily AS g (day, used) VALUES (%(day)s, 1)"
    " ON CONFLICT (day) DO UPDATE SET used = g.used + 1 WHERE g.used < %(cap)s"
    " RETURNING g.used"
)
USED = "SELECT used FROM api.gemini_daily WHERE day = %(day)s"


class CapReached(Exception):
    def __init__(self, cap: int, day: str) -> None:
        super().__init__(f"daily cap of {cap} answers reached for {day} (Pacific time)")
        self.cap, self.day = cap, day


class CapUnavailable(Exception):
    """The counter couldn't be read or written: refuse rather than call Gemini uncounted."""


def pacific_day(now: datetime | None = None) -> str:
    return (now or datetime.now(PACIFIC)).astimezone(PACIFIC).date().isoformat()


def seconds_to_pacific_midnight(now: datetime | None = None) -> int:
    """Whole seconds until the next Pacific midnight (at least 1), for Retry-After."""
    now = (now or datetime.now(PACIFIC)).astimezone(PACIFIC)
    tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), PACIFIC)
    return max(1, int((tomorrow - now).total_seconds() + 0.999999))


class PgDailyCap:
    """take() counts one Gemini call for today, or raises CapReached / CapUnavailable."""

    def __init__(self, pool, cap: int, today: Callable[[], str] = pacific_day) -> None:
        if cap < 1:
            raise ValueError(f"GEMINI_DAILY_CAP must be >= 1, got {cap}")
        self.pool, self.cap, self.today = pool, cap, today
        self._ready = False
        self._lock = threading.Lock()

    def _ensure_table(self, con) -> None:
        with self._lock:
            if not self._ready:  # CREATE ... IF NOT EXISTS, once per process
                con.execute(DDL)
                self._ready = True

    def take(self) -> int:
        """The count after this call (1..cap)."""
        day = self.today()
        try:
            with self.pool.connection() as con:
                self._ensure_table(con)
                row = con.execute(TAKE, {"day": day, "cap": self.cap}).fetchone()
        except Exception as error:  # any database or pool failure: fail closed
            raise CapUnavailable(type(error).__name__) from error
        if row is None:
            raise CapReached(self.cap, day)
        return int(row[0])

    def used(self) -> int:
        """Today's count (0 before the first call); for checks and tests, not for deciding."""
        day = self.today()
        with self.pool.connection() as con:
            self._ensure_table(con)
            row = con.execute(USED, {"day": day}).fetchone()
        return 0 if row is None else int(row[0])
