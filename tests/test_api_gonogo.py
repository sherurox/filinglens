"""Render go/no-go helpers: docker stats parsing, percentile, the gates, the rerun rule (FL-M9 T9).

The run itself needs Docker, Neon and Gemini, so only the pure parts are tested here; the rule
file is checked to be the one the evaluator reads.
"""

import json
import subprocess
from pathlib import Path

import pytest

from filinglens.api.gonogo import (
    check_rerun,
    evaluate,
    mem_usage,
    parse_mib,
    percentile,
    rule_is_committed,
    stats_records,
)

RULE = json.loads(Path("bench/m9_render_rule.json").read_text())


def passing() -> dict:
    return {"oom_killed": False, "running_at_end": True, "mem_peak_mib": 300.0,
            "cold_start_s": 40.0, "search_p95_s": 2.5, "answer_status": 200, "answer_s": 4.0,
            "unexpected_non_2xx": 0}  # fmt: skip


def test_parse_docker_sizes():
    assert parse_mib("123.4MiB") == 123.4
    assert parse_mib("1.5GiB") == 1536.0
    assert parse_mib("512KiB") == 0.5
    assert parse_mib("0B") == 0.0
    assert mem_usage("301.2MiB / 512MiB") == (301.2, 512.0)
    with pytest.raises(ValueError):
        parse_mib("12 parsecs")


def test_stats_lines_survive_terminal_escape_codes():
    frame = '\x1b[2J\x1b[H{"MemUsage":"100MiB / 512MiB","CPUPerc":"9.98%"}\n{broken\n'
    assert stats_records(frame) == [{"MemUsage": "100MiB / 512MiB", "CPUPerc": "9.98%"}]


def test_percentile_interpolates_like_numpy():
    xs = [float(x) for x in range(1, 21)]  # 1..20
    assert percentile(xs, 0.5) == 10.5
    assert percentile(xs, 0.95) == pytest.approx(19.05)
    assert percentile([7.0], 0.95) == 7.0 and percentile([], 0.95) is None


def test_all_gates_pass_means_go():
    result = evaluate(RULE, passing())
    assert result["verdict"] == "GO" and result["failed"] == []


@pytest.mark.parametrize(
    "change, gate",
    [
        ({"oom_killed": True}, "G1_memory"),
        ({"running_at_end": False}, "G1_memory"),
        ({"mem_peak_mib": 461.0}, "G1_memory"),
        ({"cold_start_s": 180.5}, "G2_cold_start"),
        ({"cold_start_s": None}, "G2_cold_start"),  # never became healthy
        ({"search_p95_s": 10.01}, "G3_search"),
        ({"answer_status": 503}, "G4_answer"),
        ({"answer_s": 61.0}, "G4_answer"),
        ({"unexpected_non_2xx": 1}, "G5_errors"),
    ],
)
def test_any_failed_gate_means_no_go(change, gate):
    result = evaluate(RULE, passing() | change)
    assert result["verdict"] == "NO-GO" and result["failed"] == [gate]


def test_thresholds_are_inclusive_at_the_limit():
    edge = passing() | {"mem_peak_mib": 460.0, "cold_start_s": 180.0, "search_p95_s": 10.0,
                        "answer_s": 60.0}  # fmt: skip
    assert evaluate(RULE, edge)["verdict"] == "GO"


def test_the_rule_allows_exactly_one_rerun_with_a_reason():
    check_rerun(0, None)
    check_rerun(1, "Neon returned 503 during /ready")
    with pytest.raises(SystemExit, match="needs --rerun-reason"):
        check_rerun(1, None)
    with pytest.raises(SystemExit, match="has been used"):
        check_rerun(2, "again")


def test_rule_must_be_committed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    rule = Path("rule.json")
    rule.write_text("{}")
    assert not rule_is_committed(rule)  # untracked
    subprocess.run([*git, "add", "rule.json"], check=True)
    subprocess.run([*git, "commit", "-qm", "rule"], check=True)
    assert rule_is_committed(rule)
    rule.write_text('{"changed": true}')
    assert not rule_is_committed(rule)  # edited after the commit
