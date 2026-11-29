"""Evidently data-drift report, FY2019 (reference) vs FY2025 (current) (FL-M7 T6).

Runs in its own venv: Evidently 0.7.23 (Apache-2.0) doesn't import with the project's pandas 3
(it uses a pandas internal removed in 3.0), so ~/venvs/fl-evidently holds evidently 0.7.23 with
pandas 2.x (decision 29 Nov). This module reads only the T5 rows file and writes the HTML and the
per-column results; the "which categories drifted" decision is eval/drift_report.py (company-level
test, main environment). Evidently's per-column tests treat the 1,024 rows per year as independent,
so they are read as a screen (bench/m7_drift_rule.json).

    PYTHONPATH=src ~/venvs/fl-evidently/bin/python -m filinglens.eval.drift_html

Columns: numerical n_words, digit_word_share, chosen_confidence; categorical category and the 10
theme flags (0/1). The preset runs with the installed version's default tests and thresholds.
Module-level imports are standard library only, so the helpers are tested in the main environment.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROWS = Path("data/interim/eval/drift_rows.parquet")
RULE = Path("bench/m7_drift_rule.json")
HTML = Path("bench/drift_report.html")
OUT = Path("bench/drift_evidently.json")
YEARS = (2019, 2025)
NUMERICAL = ["n_words", "digit_word_share", "chosen_confidence"]
THRESHOLD = re.compile(r"threshold=([0-9.eE+-]+)")
COLUMN = re.compile(r"column=([^,)]+)")
METHOD = re.compile(r"method=([^,)]+)")


def columns(names: list[str]) -> tuple[list[str], list[str]]:
    """(numerical, categorical) columns of the rows file that go into the report."""
    themes = sorted(n for n in names if n.startswith("theme_"))
    numerical = [n for n in NUMERICAL if n in names]
    return numerical, ["category", *themes]


def column_results(metrics: list[dict]) -> list[dict]:
    """Per-column drift from a snapshot's metrics: Evidently 0.7 names each column's metric like
    "ValueDrift(column=n_words,method=K-S p_value,threshold=0.05)" with the score as its value.
    A p-value method drifts when score < threshold; a distance method when score >= threshold.
    Metrics that aren't per-column drift (e.g. the drifted-columns count) are skipped."""
    out = []
    for m in metrics:
        name = str(m.get("metric_id") or m.get("metric_name") or "")
        col, thr, method = COLUMN.search(name), THRESHOLD.search(name), METHOD.search(name)
        value = m.get("value")
        if not name.startswith("ValueDrift") or col is None or not isinstance(value, int | float):
            continue
        threshold = float(thr.group(1)) if thr else None
        method_name = method.group(1) if method else None
        p_value = method_name is not None and "p_value" in method_name
        drifted = None
        if threshold is not None:  # bool(): Evidently's scores are numpy floats
            drifted = bool(value < threshold) if p_value else bool(value >= threshold)
        out.append(
            {
                "column": col.group(1),
                "method": method_name,
                "score": float(value),
                "threshold": threshold,
                "score_is_p_value": p_value,
                "drifted": drifted,
            }
        )
    return sorted(out, key=lambda r: r["column"])


def drifted_share(metrics: list[dict]) -> dict | None:
    """The preset's dataset-level count and share of drifted columns, if present."""
    for m in metrics:
        name = str(m.get("metric_id") or m.get("metric_name") or "")
        if name.startswith("DriftedColumnsCount") and isinstance(m.get("value"), dict):
            return {"metric": name, **m["value"]}
    return None


def main(argv: list[str] | None = None) -> None:
    import importlib.metadata as md

    import pandas as pd
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    argv = sys.argv[1:] if argv is None else argv
    if not RULE.is_file():
        raise SystemExit(f"{RULE} must be written and committed before the drift report")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    frame = pd.read_parquet(ROWS)
    numerical, categorical = columns(list(frame.columns))
    data = frame[numerical + categorical].copy()
    for c in categorical:
        data[c] = data[c].astype(str)  # flags 0/1 and category labels as categories
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)
    reference = Dataset.from_pandas(
        data[frame["period_year"] == YEARS[0]].reset_index(drop=True), data_definition=definition
    )
    current = Dataset.from_pandas(
        data[frame["period_year"] == YEARS[1]].reset_index(drop=True), data_definition=definition
    )
    report = Report([DataDriftPreset(columns=numerical + categorical)])
    snapshot = report.run(current_data=current, reference_data=reference)
    HTML.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(HTML))
    raw = snapshot.dict()
    metrics = raw.get("metrics", [])
    record = {
        "command": "PYTHONPATH=src ~/venvs/fl-evidently/bin/python -m filinglens.eval.drift_html",
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {p: md.version(p) for p in ("evidently", "pandas", "numpy", "scipy")},
        "reference": f"FY{YEARS[0]}",
        "current": f"FY{YEARS[1]}",
        "rows": {str(y): int((frame["period_year"] == y).sum()) for y in YEARS},
        "numerical_columns": numerical,
        "categorical_columns": categorical,
        "preset": "DataDriftPreset, default tests and thresholds of the installed version",
        "drifted_columns": drifted_share(metrics),
        "columns": column_results(metrics),
        "html": str(HTML),
        "raw_metrics": metrics,
    }
    OUT.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(
        json.dumps({k: v for k, v in record.items() if k != "raw_metrics"}, indent=2, default=str)
    )


if __name__ == "__main__":
    main()
