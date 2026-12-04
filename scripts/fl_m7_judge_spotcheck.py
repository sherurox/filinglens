"""Judge spot-check (FL-M7 T8): the stored faithfulness verdicts behind chosen answers.

    uv run python scripts/fl_m7_judge_spotcheck.py --split test --qid test-016 test-008

Reads eval_cache/<split>/samples.jsonl, eval_cache/<split>/judge.jsonl and bench/eval_<split>.json
(no model, no network). Faithfulness's NLI step returns a list of statements, each with a verdict
(1 supported, 0 not) and a reason. Each such list in the cache is matched to the sample whose
answer shares the most words with its statements. As a check of that matching, every sample's
faithfulness is recomputed from its list (supported / statements) and compared with the recorded
score. For the chosen answers the answer text and every statement with its verdict and reason are
printed and written to bench/eval_spotcheck_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WORD = re.compile(r"[a-z0-9$%][a-z0-9$%.,]*")


def words(text: str) -> set[str]:
    return {w.strip(".,") for w in WORD.findall(text.lower())}


def reply_json(value: dict):
    try:
        return json.loads(value["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None


def verdict_lists(obj):
    """Every list of objects that carry a 'verdict' key, anywhere in a reply."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from verdict_lists(v)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, dict) and "verdict" in x for x in obj):
            yield obj
        else:
            for v in obj:
                yield from verdict_lists(v)


def field(item: dict, *names: str) -> str:
    for k, v in item.items():
        if isinstance(v, str) and any(n in k.lower() for n in names):
            return v
    return ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="test")
    p.add_argument("--qid", nargs="+", required=True)
    args = p.parse_args()
    d = Path("eval_cache") / args.split
    samples = [json.loads(x) for x in (d / "samples.jsonl").read_text().splitlines() if x]
    recorded = {
        r["qid"]: r["scores"].get("faithfulness")
        for r in json.loads(Path(f"bench/eval_{args.split}.json").read_text())["rows"]
    }
    answer_words = {s["qid"]: words(s["response"]) for s in samples}
    found: dict[str, list[list[dict]]] = {}
    lists = 0
    for line in (d / "judge.jsonl").read_text().splitlines():
        reply = reply_json(json.loads(line)["value"]) if line else None
        for items in verdict_lists(reply):
            lists += 1
            stmt = set().union(*(words(field(i, "statement")) for i in items))
            overlap = {q: len(stmt & w) / max(len(stmt), 1) for q, w in answer_words.items()}
            best = max(overlap, key=overlap.get)
            found.setdefault(best, []).append(items)

    check = {}
    for s in samples:
        got = found.get(s["qid"], [])
        if len(got) != 1:
            check[s["qid"]] = {"verdict_lists": len(got), "matches_recorded": False}
            continue
        verdicts = [int(i["verdict"]) for i in got[0]]
        score = round(sum(verdicts) / len(verdicts), 6)
        same = recorded.get(s["qid"]) is not None and abs(score - recorded[s["qid"]]) < 1e-6
        check[s["qid"]] = {"recomputed": score, "recorded": recorded.get(s["qid"]),
                           "matches_recorded": same}  # fmt: skip

    chosen = []
    for qid in args.qid:
        s = next(x for x in samples if x["qid"] == qid)
        items = found.get(qid, [[]])[0]
        chosen.append(
            {
                "qid": qid,
                "faithfulness": recorded.get(qid),
                "question": s["user_input"],
                "answer": s["response"],
                "statements": [
                    {
                        "verdict": int(i["verdict"]),
                        "statement": field(i, "statement"),
                        "reason": field(i, "reason"),
                    }
                    for i in items
                ],
            }
        )
    out = {
        "command": "uv run python scripts/fl_m7_judge_spotcheck.py --split "
        + args.split
        + " --qid "
        + " ".join(args.qid),
        "verdict_lists_in_cache": lists,
        "samples": len(samples),
        "all_recomputed_match_recorded": all(c["matches_recorded"] for c in check.values()),
        "mismatches": {q: c for q, c in check.items() if not c["matches_recorded"]},
        "chosen": chosen,
    }
    Path(f"bench/eval_spotcheck_{args.split}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
