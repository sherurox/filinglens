"""Red run for the FL-M7 eval gate (T9): make every test answer carry one unsupported claim.

    git switch -c m7-gate-red
    uv run python scripts/fl_m7_gate_red.py
    # judge server up; re-judge faithfulness only (the gate's metric):
    uv run --group api --group eval python -m filinglens.eval.rag run --split test --allow-test \
        --mode record --metrics faithfulness
    uv run --group eval python -m filinglens.eval.rag gate      # must fail on the drop itself

Only on a throwaway branch: it rewrites eval_cache/test/samples.jsonl in place. The sentence is
plainly unsupported by any 10-K excerpt, and it is cited like the crew's sentences, so the citation
format gives the judge no hint. Re-judging the changed answers stores new cache entries, so the gate
then fails because faithfulness drops, not because of a cache miss.
"""

from __future__ import annotations

import json
from pathlib import Path

SAMPLES = Path("eval_cache/test/samples.jsonl")
UNSUPPORTED = (
    "In the same year, the company also announced it would move its headquarters to Reykjavik,"
    " Iceland [1]."
)


def fabricate(sample: dict) -> dict:
    return sample | {"response": sample["response"].rstrip() + " " + UNSUPPORTED}


def main() -> None:
    rows = [json.loads(x) for x in SAMPLES.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(UNSUPPORTED in r["response"] for r in rows):
        raise SystemExit("already applied")
    out = [fabricate(r) for r in rows]
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out)
    SAMPLES.write_text(text, encoding="utf-8")
    print(f"{len(out)} answers now end with: {UNSUPPORTED}")


if __name__ == "__main__":
    main()
