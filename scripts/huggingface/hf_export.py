"""Builds the two Hugging Face folders from the measured files, and refuses if anything differs.

Run from the repository's root:
    uv run python scripts/huggingface/hf_export.py

Reads   the adapter, the teacher labels, the silver sets, the paragraphs and the batch labels
Writes  ~/hf-upload/model and ~/hf-upload/dataset (outside the repository). Uploads nothing.

Every count and fingerprint is compared with the recorded measurement (bench/*.json and
gold/MANIFEST.json), so the numbers on the two pages belong to exactly these files.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from filinglens.app.batch_tag import latest_by_key, load_frame, read_records
from filinglens.extract.silver_label import check, user_message
from filinglens.train.sft_data import completion

HERE = Path(__file__).resolve().parent
ADAPTER = Path("data/interim/serve/student-v1/adapter")
TEACHER = Path("data/interim/teacher/filtered.jsonl")
SFT_TEACHER = Path("data/interim/sft/teacher.jsonl")
TASKS = Path("data/interim/label_tasks/risk_tasks.json")
CORPUS = Path("data/interim/risk_paragraphs.parquet")
SILVER_RAW = Path("gold/silver_raw/ibm-granite-granite-4-1-3b.jsonl")
FILE_SIZE = (2198, 294)  # reports and companies in the paragraph file (docs/DATA.md, FL-M3)
TRAINED_ON = 1500  # bench/sft_teacher-n1500-r16-lr0.0002-e1.json: the first 1,500 teacher rows


def need(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"STOPPED. This check failed: {message}")
    print(f"  ok  {message}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bench(name: str) -> dict:
    return json.loads(Path("bench", name).read_text())


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def filing_url(cik: int, accession: str) -> str:
    folder = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}-index.htm"


def write(rows: list[dict] | pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    for column in ("severity", "first_seen_year"):
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(table, path, compression="zstd", row_group_size=20_000)
    print(f"      {path.name}: {len(frame):,} rows, {path.stat().st_size / 1e6:.1f} MB")


def build_model(out: Path) -> None:
    print("Model")
    recorded = bench("student_fetch.json")["registry_files"]
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in recorded.items():
        if name == "README.md":  # the empty template PEFT writes; replaced by the model page
            continue
        need(sha(ADAPTER / name) == digest, f"{name} is the measured file")
        shutil.copyfile(ADAPTER / name, out / name)
    config = json.loads((out / "adapter_config.json").read_text())
    need(config["base_model_name_or_path"] == "Qwen/Qwen3-1.7B", "the adapter names its base model")
    shutil.copyfile("docs/labeling/silver_prompt.md", out / "prompt.md")
    shutil.copyfile("LICENSE", out / "LICENSE")
    for name in ("README.md", "example.py"):
        shutil.copyfile(HERE / "model" / name, out / name)


def build_dataset(out: Path) -> None:
    names = pd.read_csv("dbt/seeds/universe.csv").set_index("cik")["name"].to_dict()

    def source(row: dict, accession: str) -> dict:
        cik = int(row["cik"])
        return {"para_id": row["para_id"], "company": names[cik], "ticker": row["ticker"],
                "cik": cik, "sector": row["sector"], "period_year": int(row["period_year"]),
                "filing_url": filing_url(cik, accession), "heading": row["heading"],
                "text": row["text"]}  # fmt: skip

    print("Dataset: silver")
    for name, digest in json.loads(Path("gold/MANIFEST.json").read_text())["files"].items():
        if name.startswith("gold/risk_paragraphs"):
            need(sha(Path(name)) == digest, f"{name} is the recorded file")
    tasks = {t["para_id"]: t for t in json.loads(TASKS.read_text())}
    reasons = {r["para_id"]: r.get("rationale", "") for r in jsonl(SILVER_RAW)}
    for split, published in (("train", "train"), ("dev", "validation"), ("test", "test")):
        rows = []
        for r in jsonl(Path(f"gold/risk_paragraphs.{split}.jsonl")):
            view = r | {"first_seen": tasks[r["para_id"]]["first_seen"]}
            same = tasks[r["para_id"]].get("text", r["text"]) == r["text"]
            need_quiet(same, f"{r['para_id']}: text changed")
            rows.append(source(r, r["para_id"].rsplit(":", 1)[0]) | {
                "category": r["category"], "severity": r["severity"],
                "first_seen_year": r["first_seen_year"], "rationale": reasons[r["para_id"]],
                "second_labeler_category": r["check_category"],
                "labelers_agree": r["models_agree_category"], "user_message": user_message(view),
            })  # fmt: skip
        write(rows, out / "silver" / f"{published}.parquet")

    print("Dataset: teacher")
    recorded = bench("sft_data.json")["teacher"]["sha256"]
    need(sha(TEACHER) == recorded, "teacher labels are the recorded file")
    teacher = jsonl(TEACHER)
    need(len(teacher) == bench("teacher_filter.json")["kept"], f"{len(teacher):,} teacher labels")
    if SFT_TEACHER.is_file():
        need([r["id"] for r in jsonl(SFT_TEACHER)] == [r["para_id"] for r in teacher],
             "same order as the training file")  # fmt: skip
    rows = []
    for i, r in enumerate(teacher):
        answer = r["answer"]
        need_quiet(not check(answer, int(r["task"]["period_year"])), f"{r['para_id']}: bad answer")
        rows.append(source(r["task"], r["task"]["accession"]) | {
            "category": answer["category"], "severity": answer["severity"],
            "first_seen_year": answer["first_seen_year"], "rationale": answer["rationale"],
            "confidence": r["confidence"], "trained_student_v1": i < TRAINED_ON,
            "user_message": user_message(r["task"]),
            "answer_json": completion(answer)[0]["content"],
        })  # fmt: skip
    write(rows, out / "teacher" / "train.parquet")

    print("Dataset: all")
    totals, run_dir = bench("batch_tag.json")["totals"], Path(bench("batch_tag.json")["run_dir"])
    manifest = json.loads((run_dir / "MANIFEST.json").read_text())
    need(sha(CORPUS) == manifest["corpus_sha256"], "the paragraphs are the ones that were labeled")
    frame = load_frame(CORPUS)
    labels = latest_by_key(read_records(run_dir))
    recs = [labels.get(k) for k in frame["key"]]
    need(len(frame) == totals["paragraphs"] and all(r and r["error"] is None for r in recs),
         f"{len(frame):,} paragraphs, each with one answer")  # fmt: skip
    size = (frame["accession"].nunique(), frame["cik"].nunique())
    need(size == FILE_SIZE, f"{size[0]:,} reports from {size[1]} companies")
    valid = [bool(r["valid"]) for r in recs]
    n_valid = sum(valid)
    need(n_valid == totals["valid"], f"{n_valid:,} valid labels, {len(valid) - n_valid} invalid")
    category = [r["category"] if v else None for r, v in zip(recs, valid, strict=True)]
    counts = pd.Series(category).value_counts().to_dict()
    need(counts == totals["categories_valid"], "category counts equal bench/batch_tag.json")
    split = pd.read_csv("gold/splits.csv").set_index("cik")["split"].to_dict()
    urls = [filing_url(c, a) for c, a in zip(frame["cik"], frame["accession"], strict=True)]
    first = [r["first_seen_year"] if v else None for r, v in zip(recs, valid, strict=True)]
    everything = pd.DataFrame({
        "para_id": frame["para_id"], "company": frame["cik"].map(names), "ticker": frame["ticker"],
        "cik": frame["cik"], "sector": frame["sector"], "period_year": frame["period_year"],
        "report_date": frame["report_date"].astype(str),
        "filing_url": urls,
        "heading": frame["heading"], "text": frame["text"], "n_words": frame["n_words"],
        "category": category, "label_valid": valid,
        "first_seen_year": first,
        "company_split": frame["cik"].map(split),
    })  # fmt: skip
    need(everything["company"].notna().all(), "every paragraph has its company's name")
    write(everything, out / "all" / "train.parquet")
    for name in ("README.md", "LICENSE.md"):
        shutil.copyfile(HERE / "dataset" / name, out / name)


def need_quiet(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"STOPPED. This check failed: {message}")


def no_private_paths(root: Path) -> None:
    text = [p for p in root.rglob("*") if p.suffix in {".md", ".json", ".py", ".jinja"}]
    bad = [p.name for p in text if any(s in p.read_text() for s in ("/home/", "/mnt/"))]
    need(not bad, f"no private paths in the {len(text)} text files {bad or ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path.home() / "hf-upload")
    out = parser.parse_args().out
    if out.exists():
        raise SystemExit(f"{out} already exists: rename or remove it first")
    build_model(out / "model")
    build_dataset(out / "dataset")
    no_private_paths(out)
    print(f"\nREADY: {out}. Nothing was uploaded.")


if __name__ == "__main__":
    main()
