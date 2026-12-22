"""Outside check of the deployed Render API (FL-M9 T10, spec M9.5).

From outside, in order:
1. wake: GET /health until it answers (a Free service asleep after 15 idle minutes takes about
   a minute to start); the time is recorded;
2. GET /ready (database through the pool), GET /companies;
3. 10 POST /search (the first 2 tickers x the 5 go/no-go questions) and 1 POST /answer (the only
   Gemini call);
4. CORS: a preflight from the allowed origin gets Access-Control-Allow-Origin, one from another
   origin doesn't; an oversized body gets 413 (before any model call);
5. idle: no request for --idle-s seconds (default 420: past Neon's 5-minute suspend, under
   Render's 15-minute spin-down), then GET /ready and one POST /search: FL-M8's failure case
   (Neon closed the idle connection and every database route returned 500) on the real host.
Writes bench/render_check.json. Nothing secret is needed: it is a public URL.

    uv run python -m filinglens.api.render_check --url https://<service>.onrender.com \\
        --image ghcr.io/sherurox/filinglens-api:933a32f
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from filinglens.api.gonogo import percentile

QUESTIONS = json.loads(Path("bench/m9_render_rule.json").read_text())["workload"]["search"][
    "questions"
]
ANSWER = {"ticker": "AEP", "question": "What affects the ability to build generation capacity?"}
SITE = "https://sherurox.github.io"
OUT = Path("bench/render_check.json")


def timed(client, method: str, path: str, log: list, **kw) -> tuple[object, float]:
    """One request: (response or the error's type name, seconds); appended to the log."""
    started = time.monotonic()
    try:
        r = client.request(method, path, **kw)
        status = r.status_code
    except Exception as error:  # a network failure is a result to record, not a crash
        r, status = type(error).__name__, f"error: {type(error).__name__}"
    seconds = round(time.monotonic() - started, 3)
    log.append({"method": method, "path": path, "status": status, "s": seconds})
    return r, seconds


def status_of(r) -> int | str:
    return r.status_code if hasattr(r, "status_code") else f"error: {r}"


def run(
    client,
    idle_s: float,
    wake_timeout_s: float = 240.0,
    sleep: Callable[[float], None] = time.sleep,
    origin: str = SITE,
) -> dict:
    """The whole check against one httpx.Client (its base_url is the service)."""
    log: list[dict] = []
    out: dict = {}

    started = time.monotonic()
    health = None
    while time.monotonic() - started < wake_timeout_s:
        health, _ = timed(client, "GET", "/health", log)
        if status_of(health) == 200:
            break
        sleep(2)
    out["wake_s"] = round(time.monotonic() - started, 2) if status_of(health) == 200 else None
    out["health"] = health.json() if status_of(health) == 200 else status_of(health)
    out["request_id_header"] = hasattr(health, "headers") and "x-request-id" in health.headers

    ready, out["ready_s"] = timed(client, "GET", "/ready", log)
    out["ready"] = ready.json() if status_of(ready) == 200 else status_of(ready)
    companies, _ = timed(client, "GET", "/companies", log)
    tickers = sorted(c["ticker"] for c in companies.json()["companies"]) \
        if status_of(companies) == 200 else []  # fmt: skip
    out["companies"] = len(tickers)

    searches = []
    for ticker in tickers[:2]:
        for question in QUESTIONS:
            r, s = timed(client, "POST", "/search", log,
                         json={"ticker": ticker, "question": question, "k": 10})  # fmt: skip
            searches.append((status_of(r), s))
    ok = [s for status, s in searches if status == 200]
    out["search"] = {"n": len(searches), "ok": len(ok),
                     "p50_s": round(percentile(ok, 0.5), 3) if ok else None,
                     "p95_s": round(percentile(ok, 0.95), 3) if ok else None,
                     "statuses": sorted({str(status) for status, _ in searches})}  # fmt: skip

    answer, out_s = timed(client, "POST", "/answer", log, json=ANSWER,
                          headers={"X-User": "render-check"})  # fmt: skip
    out["answer"] = {"status": status_of(answer), "s": out_s,
                     "citations": len(answer.json().get("citations", []))
                     if status_of(answer) == 200 else None}  # fmt: skip

    preflight = {"Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"}  # fmt: skip
    allowed, _ = timed(client, "OPTIONS", "/answer", log, headers={"Origin": origin} | preflight)
    other, _ = timed(client, "OPTIONS", "/answer", log,
                     headers={"Origin": "https://example.com"} | preflight)  # fmt: skip
    out["cors"] = {
        "allowed_origin": origin,
        "allowed_status": status_of(allowed),
        "allowed_acao": allowed.headers.get("access-control-allow-origin")
        if hasattr(allowed, "headers") else None,
        "other_status": status_of(other),
        "other_acao": other.headers.get("access-control-allow-origin")
        if hasattr(other, "headers") else None,
    }  # fmt: skip
    big, _ = timed(client, "POST", "/answer", log,
                   json={"ticker": "AEP", "question": "x" * 5000})  # fmt: skip
    out["oversized_body_status"] = status_of(big)

    sleep(idle_s)  # no request at all: Neon suspends and closes the pool's idle connection
    after_ready, after_ready_s = timed(client, "GET", "/ready", log)
    after_search, after_search_s = timed(
        client, "POST", "/search", log, json={"ticker": ANSWER["ticker"],
                                              "question": QUESTIONS[0], "k": 10}
    )  # fmt: skip
    out["after_idle"] = {
        "idle_s": idle_s,
        "ready_status": status_of(after_ready),
        "ready_s": after_ready_s,
        "search_status": status_of(after_search),
        "search_s": after_search_s,
    }
    out["checks"] = {
        "woke": out["wake_s"] is not None,
        "ready": isinstance(out["ready"], dict) and out["ready"].get("database") is True,
        "companies_77": out["companies"] == 77,
        "search_all_ok": out["search"]["ok"] == out["search"]["n"] == 10,
        "answer_200": out["answer"]["status"] == 200,
        "cors_allowed": out["cors"]["allowed_acao"] == origin,
        "cors_other_refused": out["cors"]["other_acao"] is None,
        "body_cap_413": out["oversized_body_status"] == 413,
        "after_idle_ready_200": out["after_idle"]["ready_status"] == 200,
        "after_idle_search_200": out["after_idle"]["search_status"] == 200,
        "request_id_header": out["request_id_header"],
    }
    out["all_ok"] = all(out["checks"].values())
    out["requests"] = log
    return out


def main(argv: list[str] | None = None) -> None:
    import httpx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--image", required=True, help="the image the service runs (recorded)")
    parser.add_argument("--idle-s", type=float, default=420.0)
    parser.add_argument("--out", type=Path, default=OUT)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if not args.url.startswith("https://"):
        raise SystemExit("--url must be the https:// service URL")
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=120.0) as client:
        result = run(client, args.idle_s)
    record = {
        "command": " ".join(["python -m filinglens.api.render_check", *map(shlex.quote, argv)]),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "url": args.url,
        "image": args.image,
        **result,
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "requests"}, indent=2))
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()
