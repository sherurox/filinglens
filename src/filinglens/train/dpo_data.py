"""DPO preference pairs for the FL-M4 student (FL-M8 T8; rule bench/m8_dpo_data_rule.json).

Three steps:
    uv run python -m filinglens.train.dpo_data candidates              # train-split prompts + refs
    ~/venvs/fl-gpu/bin/python -m filinglens.train.dpo_data generate    # the student answers them
    uv run python -m filinglens.train.dpo_data build                   # 200 pairs + guards + stats

A pair is (prompt, chosen = the reference answer, rejected = the shipped student's own answer)
for a training prompt the student gets wrong: invalid JSON, a rule violation, or another
category. Silver train rows come first (silver is what dev and test score against), then
teacher rows the adapter never trained on. The rejected answer is re-serialized exactly like
the chosen one (compact JSON, schema key order), so the pair differs only in content.

Top-level imports are standard library only (vLLM is imported inside `generate`), so the pure
helpers run in CI and in either venv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

SFT = Path("data/interim/sft")
OUT = Path("data/interim/dpo")
GOLD = Path("gold")
ADAPTER = Path("data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter")
MODEL = "Qwen/Qwen3-1.7B"
RULE = "bench/m8_dpo_data_rule.json"
ANSWER_KEYS = ("rationale", "category", "severity", "first_seen_year", "unsure")
TEACHER_FROM = 1800  # rows 0..1499 trained the adapter, 1500..1799 were Optuna's held-out slice
TEACHER_N = 2400
N_PAIRS = 200
YEAR = re.compile(r"Paragraph's fiscal year: (\d{4})\.")


class Stop(Exception):
    """Nothing is written: a guard failed or there are too few qualifying rows."""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(answer: dict) -> str:
    """The answer as the SFT completions are written: compact JSON in schema key order."""
    return json.dumps(
        {k: answer[k] for k in ANSWER_KEYS}, ensure_ascii=False, separators=(",", ":")
    )


def period_year(prompt: list[dict]) -> int:
    """The paragraph's fiscal year, from the user message (needed by the labeling rules)."""
    match = YEAR.search(prompt[-1]["content"])
    if not match:
        raise ValueError('no "Paragraph\'s fiscal year" in the user message')
    return int(match.group(1))


def select_candidates(silver: list[dict], teacher: list[dict], start: int, n: int) -> list[dict]:
    """All silver examples, then teacher examples start..start+n-1 in file order."""
    keep = ("id", "source", "cik", "prompt", "completion")
    rows = [{k: e[k] for k in keep} for e in silver]
    rows += [
        {k: e[k] for k in keep} | {"teacher_row": start + i}
        for i, e in enumerate(teacher[start : start + n])
    ]
    if len({r["id"] for r in rows}) != len(rows):
        raise Stop("duplicate ids among the candidates")
    return rows


def judge(candidate: dict, raw: str, check) -> dict:
    """The student's answer against the reference: parsed fields, problems, qualifies?"""
    reference = json.loads(candidate["completion"][0]["content"])
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "student_category": None,
            "problems": [f"invalid JSON: {exc}"],
            "rejected": raw,
            "qualifies": True,
            "reference_category": reference["category"],
        }
    problems = check(answer, period_year(candidate["prompt"]))
    rejected = compact(answer)
    differs = answer["category"] != reference["category"]
    return {
        "student_category": answer["category"],
        "problems": problems,
        "rejected": rejected,
        "qualifies": bool(problems) or differs,
        "reference_category": reference["category"],
    }


def build_pairs(candidates: list[dict], judged: dict[str, dict], n_pairs: int) -> list[dict]:
    """Qualifying silver rows first, then teacher rows, in file order, up to n_pairs."""
    ordered = [c for c in candidates if c["source"] == "silver"]
    ordered += [c for c in candidates if c["source"] == "teacher"]
    pairs = []
    for c in ordered:
        j = judged[c["id"]]
        if not j["qualifies"]:
            continue
        chosen = c["completion"][0]["content"]
        if j["rejected"] == chosen:
            continue  # can't happen for a qualifying row; kept as a guard
        pairs.append(
            {
                "id": c["id"],
                "source": c["source"],
                "cik": c["cik"],
                "prompt": c["prompt"],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": j["rejected"]}],
                "chosen_category": j["reference_category"],
                "rejected_category": j["student_category"],
                "rejected_problems": j["problems"],
            }
        )
        if len(pairs) == n_pairs:
            return pairs
    raise Stop(f"only {len(pairs)} qualifying rows for {n_pairs} pairs: raise --teacher-n")


def guard(pairs: list[dict], train_ciks: set[int], heldout_ids: set[str]) -> dict:
    leaks = {
        "pairs_from_non_train_companies": sum(p["cik"] not in train_ciks for p in pairs),
        "pairs_with_dev_or_test_para_id": sum(p["id"] in heldout_ids for p in pairs),
        "pairs_with_chosen_equal_rejected": sum(p["chosen"] == p["rejected"] for p in pairs),
    }
    if any(leaks.values()):
        raise Stop(f"guards failed, nothing written: {leaks}")
    return leaks


def describe(candidates: list[dict], judged: dict[str, dict], pairs: list[dict]) -> dict:
    by_source = {}
    for source in ("silver", "teacher"):
        rows = [c for c in candidates if c["source"] == source]
        js = [judged[c["id"]] for c in rows]
        by_source[source] = {
            "candidates": len(rows),
            "student_invalid": sum(bool(j["problems"]) for j in js),
            "student_category_differs": sum(
                j["student_category"] is not None
                and j["student_category"] != j["reference_category"]
                for j in js
            ),
            "qualifying": sum(j["qualifies"] for j in js),
            "pairs": sum(p["source"] == source for p in pairs),
        }
    last_teacher = max(
        (c.get("teacher_row", -1) for c in candidates if c["id"] in {p["id"] for p in pairs}),
        default=-1,
    )
    return {
        "by_source": by_source,
        "pairs": len(pairs),
        "last_teacher_row_used": last_teacher,
        "chosen_categories": dict(Counter(p["chosen_category"] for p in pairs).most_common()),
        "rejected_categories": dict(
            Counter(str(p["rejected_category"]) for p in pairs).most_common()
        ),
        "top_confusions": [
            {"chosen": a, "rejected": b, "pairs": n}
            for (a, b), n in Counter(
                (p["chosen_category"], str(p["rejected_category"])) for p in pairs
            ).most_common(10)
        ],
    }


# ---------- steps ----------


def cmd_candidates(args: argparse.Namespace) -> dict:
    silver = read_jsonl(args.sft / "silver.jsonl")
    teacher = read_jsonl(args.sft / "teacher.jsonl")
    if len(teacher) < args.teacher_from + args.teacher_n:
        raise Stop(f"teacher.jsonl has {len(teacher)} rows")
    rows = select_candidates(silver, teacher, args.teacher_from, args.teacher_n)
    write_jsonl(args.out / "candidates.jsonl", rows)
    return {
        "candidates": len(rows),
        "silver": len(silver),
        "teacher": args.teacher_n,
        "teacher_rows": [args.teacher_from, args.teacher_from + args.teacher_n - 1],
    }


def cmd_generate(args: argparse.Namespace) -> dict:
    import time

    from filinglens.extract.fields import generate

    rows = read_jsonl(args.out / "candidates.jsonl")
    gen_args = argparse.Namespace(
        model=MODEL,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        lora=args.adapter,
        max_lora_rank=16,
        tag="dpo-candidates",
        max_num_seqs=None,
    )
    started = time.perf_counter()
    raws = generate([r["prompt"] for r in rows], gen_args)
    elapsed = round(time.perf_counter() - started, 1)
    write_jsonl(
        args.out / "student.jsonl",
        [{"id": r["id"], "raw": raw} for r, raw in zip(rows, raws, strict=True)],
    )
    return {
        "answers": len(raws),
        "elapsed_s_incl_model_load": elapsed,
        "adapter": str(args.adapter),
    }


def cmd_build(args: argparse.Namespace) -> dict:
    from filinglens.extract.silver_label import check

    candidates = read_jsonl(args.out / "candidates.jsonl")
    student = {r["id"]: r["raw"] for r in read_jsonl(args.out / "student.jsonl")}
    if set(student) != {c["id"] for c in candidates}:
        raise Stop("student.jsonl doesn't answer exactly the candidates: rerun generate")
    judged = {c["id"]: judge(c, student[c["id"]], check) for c in candidates}
    pairs = build_pairs(candidates, judged, args.n_pairs)

    with (args.gold / "splits.csv").open(newline="") as f:
        train_ciks = {int(r["cik"]) for r in csv.DictReader(f) if r["split"] == "train"}
    heldout_ids = {
        json.loads(line)["para_id"]
        for split in ("dev", "test")
        for line in (args.gold / f"risk_paragraphs.{split}.jsonl").read_text().splitlines()
        if line.strip()
    }
    leaks = guard(pairs, train_ciks, heldout_ids)

    write_jsonl(args.out / "pairs.jsonl", pairs)
    files = ["candidates.jsonl", "student.jsonl", "pairs.jsonl"]
    manifest = {
        "rule": RULE,
        "files": {name: sha256_file(args.out / name) for name in files},
        "inputs": {
            p.as_posix(): sha256_file(p) for p in (args.sft / "MANIFEST.json",) if p.exists()
        },
    }
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        **describe(candidates, judged, pairs),
        "guards": leaks,
        "data_version": sha256_file(args.out / "MANIFEST.json"),
        "files": manifest["files"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["candidates", "generate", "build"])
    parser.add_argument("--sft", type=Path, default=SFT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--teacher-from", type=int, default=TEACHER_FROM)
    parser.add_argument("--teacher-n", type=int, default=TEACHER_N)
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--max-model-len", type=int, default=4608)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.84)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.teacher_from < TEACHER_FROM:
        parser.error(f"--teacher-from must be >= {TEACHER_FROM} (earlier rows trained the adapter)")

    steps = {"candidates": cmd_candidates, "generate": cmd_generate, "build": cmd_build}
    try:
        body = steps[args.command](args)
    except Stop as e:
        sys.exit(f"stopped: {e}")
    record = {
        "command": "python -m filinglens.train.dpo_data " + " ".join(argv),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "rule": RULE,
        **body,
    }
    name = "dpo_data.json" if args.command == "build" else f"dpo_data_{args.command}.json"
    args.bench.mkdir(parents=True, exist_ok=True)
    (args.bench / name).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
