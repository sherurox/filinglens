"""Render go/no-go: the public API image under Render free's limits (FL-M9 T9, spec M9.5).

Runs the GHCR image (pulled by digest) with --memory=512m --memory-swap=512m --cpus=0.1 against
Neon, drives the workload fixed in bench/m9_render_rule.json, samples memory from OUTSIDE the
container (docker stats; a sampler inside would spend the container's own 0.1 CPU), then judges
the gates of that rule and writes bench/render_gonogo.json. The rule must be committed and
unchanged before a run (the thresholds come before the numbers). Each run is appended, so an
allowed rerun keeps the first run.

    set -a; source .env; set +a
    DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.gonogo run \\
        --note "AC power, Best performance"

DATABASE_URL and GEMINI_API_KEY are passed to the container by name (-e NAME), so their values
never appear on a command line. At most one Gemini call (/answer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

RULE = Path("bench/m9_render_rule.json")
OUT = Path("bench/render_gonogo.json")
GHCR = Path("bench/ghcr_image.json")
NAME = "fl-render-gonogo"
PORT = 18081
SECRETS = ("DATABASE_URL", "GEMINI_API_KEY")
UNITS = {"B": 1 / 2**20, "KiB": 1 / 1024, "kB": 1000 / 2**20, "MiB": 1.0, "MB": 1e6 / 2**20,
         "GiB": 1024.0, "GB": 1e9 / 2**20}  # fmt: skip
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


# ---------------------------------------------------------------- pure helpers (tested)


def parse_mib(text: str) -> float:
    """ "123.4MiB" -> 123.4; docker stats sizes in B, KiB, MiB, GiB (or kB, MB, GB)."""
    match = re.fullmatch(r"\s*([0-9.]+)\s*([A-Za-z]+)\s*", text)
    if not match or match.group(2) not in UNITS:
        raise ValueError(f"not a docker size: {text!r}")
    return float(match.group(1)) * UNITS[match.group(2)]


def mem_usage(field: str) -> tuple[float, float]:
    """docker stats MemUsage "used / limit" -> (used MiB, limit MiB)."""
    used, _, limit = field.partition("/")
    return parse_mib(used), parse_mib(limit)


def stats_records(chunk: str) -> list[dict]:
    """JSON objects from a piece of `docker stats --format '{{json .}}'` output, which may carry
    terminal escape codes between frames."""
    out = []
    for line in ANSI.sub("", chunk).splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default); None for no values."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def percentile_ms(seconds: list[float], q: float) -> float | None:
    """The percentile in seconds, rounded to the millisecond; None for no values."""
    p = percentile(seconds, q)
    return None if p is None else round(p, 3)


def evaluate(rule: dict, m: dict) -> dict:
    """Each gate's value, threshold and pass flag, and the verdict (missing value = fail)."""
    g = rule["gates"]

    def le(value, limit):
        return value is not None and value <= limit

    gates = {
        "G1_memory": {
            "value": {"oom_killed": m.get("oom_killed"), "running_at_end": m.get("running_at_end"),
                      "peak_mib": m.get("mem_peak_mib")},  # fmt: skip
            "threshold": g["G1_memory"],
            "pass": m.get("oom_killed") is False and m.get("running_at_end") is True
            and le(m.get("mem_peak_mib"), g["G1_memory"]["peak_mib_max"]),
        },
        "G2_cold_start": {"value": m.get("cold_start_s"), "threshold": g["G2_cold_start"],
                          "pass": le(m.get("cold_start_s"), g["G2_cold_start"]["seconds_max"])},
        "G3_search": {"value": m.get("search_p95_s"), "threshold": g["G3_search"],
                      "pass": le(m.get("search_p95_s"), g["G3_search"]["p95_seconds_max"])},
        "G4_answer": {
            "value": {"status": m.get("answer_status"), "seconds": m.get("answer_s")},
            "threshold": g["G4_answer"],
            "pass": m.get("answer_status") == g["G4_answer"]["status"]
            and le(m.get("answer_s"), g["G4_answer"]["seconds_max"]),
        },
        "G5_errors": {"value": m.get("unexpected_non_2xx"), "threshold": g["G5_errors"],
                      "pass": le(m.get("unexpected_non_2xx"),
                                 g["G5_errors"]["unexpected_non_2xx_max"])},
    }  # fmt: skip
    failed = [name for name, gate in gates.items() if not gate["pass"]]
    return {"gates": gates, "failed": failed, "verdict": "NO-GO" if failed else "GO"}


def check_rerun(earlier_runs: int, reason: str | None) -> None:
    """The rule allows one rerun, with a written reason (a failure outside the image)."""
    if earlier_runs >= 2:
        raise SystemExit("the rule allows one rerun, and it has been used")
    if earlier_runs == 1 and not reason:
        raise SystemExit(
            "a rerun needs --rerun-reason (allowed only for a failure outside the image)"
        )


def rule_is_committed(path: Path) -> bool:
    """Tracked by git and identical to HEAD (no staged or unstaged change)."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)],
                             capture_output=True).returncode == 0  # fmt: skip
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)]).returncode == 0
    return tracked and clean


# ---------------------------------------------------------------- docker and HTTP (the run)


def docker(*args: str, check: bool = True, timeout: float = 600) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode != 0:
        raise SystemExit(f"docker {' '.join(args[:2])} failed: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


class StatsSampler(threading.Thread):
    """Streams `docker stats` for one container and keeps (seconds, used MiB, CPU %) samples."""

    def __init__(self, name: str, t0: float) -> None:
        super().__init__(daemon=True)
        self.name, self.t0 = name, t0
        self.samples: list[tuple[float, float, float | None]] = []  # seconds, MiB, CPU %
        self.proc = subprocess.Popen(
            ["docker", "stats", "--format", "{{json .}}", name],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )  # fmt: skip

    def run(self) -> None:
        assert self.proc.stdout is not None  # stdout=PIPE above
        for line in self.proc.stdout:
            for rec in stats_records(line):
                try:
                    used, _ = mem_usage(rec["MemUsage"])
                except (KeyError, ValueError):
                    continue
                cpu = rec.get("CPUPerc", "").rstrip("%")
                cpu_pct = float(cpu) if cpu.replace(".", "", 1).isdigit() else None
                seconds = round(time.monotonic() - self.t0, 2)
                self.samples.append((seconds, round(used, 1), cpu_pct))

    def stop(self) -> None:
        self.proc.terminate()
        self.join(timeout=5)

    def latest_mib(self) -> float | None:
        return self.samples[-1][1] if self.samples else None


def running(name: str) -> bool:
    return docker("inspect", "-f", "{{.State.Running}}", name, check=False) == "true"


def image_from_bench(path: Path = GHCR) -> str:
    return json.loads(path.read_text())["digests"][0]


def cmd_run(args: argparse.Namespace) -> dict:
    import httpx

    if not rule_is_committed(args.rule):
        raise SystemExit(f"{args.rule} must be committed and unchanged before the run")
    missing = [s for s in SECRETS if not os.environ.get(s)]
    if missing:
        raise SystemExit(f'set {", ".join(missing)} (DATABASE_URL="$NEON_DATABASE_URL")')
    if ".neon.tech" not in os.environ["DATABASE_URL"]:
        raise SystemExit("DATABASE_URL must be the Neon URL: the rule measures against Neon")
    rule = json.loads(args.rule.read_text())
    earlier = json.loads(args.out.read_text())["runs"] if args.out.is_file() else []
    check_rerun(len(earlier), args.rerun_reason)
    image = args.image or image_from_bench()
    docker("rm", "-f", NAME, check=False)
    pull_started = time.monotonic()
    docker("pull", "-q", image)
    pull_s = round(time.monotonic() - pull_started, 1)

    envs = [x for s in SECRETS for x in ("-e", s)]  # by name: values stay out of argv
    envs += [x for k, v in rule["environment"]["env"].items() for x in ("-e", f"{k}={v}")]
    limits = rule["environment"]["docker_run_limits"]
    m: dict = {"unexpected_non_2xx": 0}
    requests: list[dict] = []
    base = f"http://127.0.0.1:{args.port}"

    t0 = time.monotonic()
    docker("run", "-d", "--name", NAME, *limits, "-p", f"127.0.0.1:{args.port}:8080", *envs, image)
    sampler = StatsSampler(NAME, t0)
    sampler.start()
    try:
        with httpx.Client(base_url=base, timeout=args.request_timeout) as client:

            def call(method: str, path: str, expect_ok: bool = True, **kw) -> httpx.Response | None:
                started = time.monotonic()
                r: httpx.Response | None
                status: int | str
                try:
                    r = client.request(method, path, **kw)
                    status = r.status_code
                except httpx.HTTPError as error:
                    r, status = None, f"error: {type(error).__name__}"
                seconds = round(time.monotonic() - started, 3)
                requests.append({"method": method, "path": path, "status": status, "s": seconds,
                                 "ticker": (kw.get("json") or {}).get("ticker")})  # fmt: skip
                if expect_ok and not (isinstance(status, int) and 200 <= status < 300):
                    m["unexpected_non_2xx"] += 1
                return r

            deadline = t0 + args.startup_timeout
            while time.monotonic() < deadline and m.get("cold_start_s") is None:
                if not running(NAME):
                    break
                try:
                    if client.get("/health", timeout=2).status_code == 200:
                        m["cold_start_s"] = round(time.monotonic() - t0, 2)
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            m["mem_at_healthy_mib"] = sampler.latest_mib()
            if m.get("cold_start_s") is not None:
                call("GET", "/ready")
                companies = call("GET", "/companies")
                tickers = sorted(c["ticker"] for c in companies.json()["companies"])[:4] \
                    if companies is not None and companies.status_code == 200 else []  # fmt: skip
                m["search_tickers"] = tickers
                search = rule["workload"]["search"]
                for ticker in tickers:
                    for question in search["questions"]:
                        body = {"ticker": ticker, "question": question, "k": search["k"]}
                        call("POST", "/search", json=body)
                answer = rule["workload"]["answer"]
                r = call("POST", "/answer", json=answer, headers={"X-User": "render-gonogo"})
                m["answer_status"] = r.status_code if r is not None else None
                m["answer_s"] = requests[-1]["s"]
                if r is not None and r.status_code == 200:
                    body = r.json()
                    m["answer_citations"] = len(body.get("citations", []))
                time.sleep(5)
    finally:
        sampler.stop()
        state = json.loads(docker("inspect", "-f", "{{json .State}}", NAME, check=False) or "{}")
        peak = docker("exec", NAME, "cat", "/sys/fs/cgroup/memory.peak", check=False)
        logged = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True)
        logs = logged.stdout + logged.stderr
        docker("rm", "-f", NAME, check=False)

    searches = [q["s"] for q in requests if q["path"] == "/search" and q["status"] == 200]
    samples = sampler.samples
    m |= {
        "oom_killed": state.get("OOMKilled"),
        "running_at_end": state.get("Running"),
        "exit_code": state.get("ExitCode"),
        "mem_peak_mib": max((s[1] for s in samples), default=None),
        "mem_final_mib": samples[-1][1] if samples else None,
        "cgroup_memory_peak_mib": round(int(peak) / 2**20, 1) if peak.isdigit() else None,
        "mem_samples": len(samples),
        "search_n_ok": len(searches),
        "search_p50_s": percentile_ms(searches, 0.5),
        "search_p95_s": percentile_ms(searches, 0.95),
        "search_max_s": max(searches, default=None),
        "log_tracebacks": logs.count("Traceback"),
        "log_request_lines": logs.count('"event": "request"'),
        "log_uvicorn_access_lines": logs.count("HTTP/1.1"),
    }
    info = json.loads(docker("info", "--format", "{{json .}}"))
    run = {
        "command": args.command_line,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": args.note,
        "reason_for_rerun": args.rerun_reason,
        "image": image,
        "pull_s": pull_s,
        "docker": {
            k: info.get(k)
            for k in (
                "ServerVersion",
                "KernelVersion",
                "OperatingSystem",
                "CgroupVersion",
                "NCPU",
                "MemTotal",
            )
        },  # fmt: skip
        "measurements": m,
        "memory_samples": samples,
        "requests": requests,
        **evaluate(rule, m),
    }
    old = json.loads(args.out.read_text()) if args.out.is_file() else {"runs": []}
    record = {
        "rule": str(args.rule),
        "rule_sha256": hashlib.sha256(args.rule.read_bytes()).hexdigest(),
        "runs": [*old["runs"], run],
        "verdict": run["verdict"],
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--note", required=True, help='power mode, e.g. "AC power, Best performance"')
    r.add_argument("--image", default=None, help="default: bench/ghcr_image.json digests[0]")
    r.add_argument("--rule", type=Path, default=RULE)
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--port", type=int, default=PORT)
    r.add_argument("--startup-timeout", type=float, default=600.0)
    r.add_argument("--request-timeout", type=float, default=120.0)
    r.add_argument("--rerun-reason", default=None, help="required by the rule for a second run")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    args.command_line = " ".join(["python -m filinglens.api.gonogo", *map(shlex.quote, argv)])
    run = cmd_run(args)
    short = {k: run[k] for k in ("verdict", "failed", "image", "pull_s")}
    short["measurements"] = run["measurements"]
    short["gates"] = {k: {"value": v["value"], "pass": v["pass"]} for k, v in run["gates"].items()}
    print(json.dumps(short, indent=2))


if __name__ == "__main__":
    main()
