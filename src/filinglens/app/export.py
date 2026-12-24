"""Explorer export: one JSON file per universe company plus a search index (FL-M9 T4, spec M9.2).

Per company (site/src/data/export/companies/<cik>.json; CIK, not ticker, because BRK-B):
- financials: the annual figures and six ratios as each year was first reported
  (features.own_filing, data/features/annual_first_reported.parquet), one row per fiscal year end.
  Up to version 1.1.0 they were "as last reported", which mixed two bases when a year was restated
  later. Companies (mostly banks) that report none of FL-M1's revenue tags have no row there; their
  pages say so.
- risk: per fiscal year, the category counts of the FL-M9 T3 batch tags (the served student over
  every Item 1A paragraph), plus how many answers broke the label rules ("invalid") and how many
  of those were a not_a_risk attempt. Only valid labels are counted per category. Severity and
  first-seen year are not exported: FL-M8 measured silver severity at kappa 0.1422 against a
  human, and first-seen year was never checked.
- peers: the FL-M3 recommender (retrieval.peers) at the alpha committed in
  bench/peers_select.json, top 5 among all corpus companies, as its test step ranked them.
- filings: every 10-K in the risk corpus, with its EDGAR index URL (api.logic.sec_filing_url) and
  how many Item 1A paragraphs it contributed.
Fiscal year = the year of the fiscal-year-end / report date, as everywhere in FilingLens.

Search index (index.json): one entry per company with what its page has.

Deterministic: sorted keys, sorted lists, fixed rounding (money to whole dollars, ratios and
scores to 6 / 4 decimals), no timestamps or paths inside the files. `build` runs the whole
pipeline twice, refuses to write unless both passes serialize to the same bytes and every file
validates against export_schema.json (JSON Schema 2020-12), then replaces the output folder
atomically and writes bench/export.json (counts, sizes, sha256 per file, digest).

    uv run python -m filinglens.app.export build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.api.logic import sec_filing_url

EXPORT_VERSION = 1
OUT = Path("site/src/data/export")
SCHEMA = Path(__file__).with_name("export_schema.json")
UNIVERSE = Path("dbt/seeds/universe.csv")
RATIOS = Path("data/features/annual_ratios.parquet")  # the peer recommender's
FIGURES = Path("data/features/annual_first_reported.parquet")  # the page's
CORPUS = Path("data/interim/risk_paragraphs.parquet")
PEERS_SELECT = Path("bench/peers_select.json")
PROMPT = Path("docs/labeling/silver_prompt.md")
BUILD = "gptq-w4a16"
K = 5
MONEY = ("revenue", "net_income", "operating_income", "assets", "liabilities", "equity")
RATIO_COLS = ("net_margin", "operating_margin", "liabilities_to_equity", "equity_multiplier",
              "revenue_growth", "assets_growth")  # fmt: skip
CATEGORIES = (
    "macro_market",
    "competition_demand",
    "regulatory_legal",
    "technology_cyber",
    "operations_supply",
    "financial_capital",
    "people",
    "health_pandemic",
    "climate_environment",
    "geopolitical_international",
    "strategy_corporate",
)
FINANCIALS_SOURCE = (
    "SEC Financial Statement Data Sets; every figure as the first 10-K that reports the year gives "
    "it, growth against the year before in the same filing (features.own_filing); later "
    "restatements are not applied; fiscal year = year of the fiscal year end"
)
RISK_MODEL = (
    "FL-M4 student (Qwen3-1.7B + LoRA) served as gptq-w4a16 on vLLM, FL-M9 T3 batch run "
    "(bench/batch_tag.json); labels are agreement with the silver labeler, not checked by hand"
)
RISK_NOTE = (
    "Counts of valid category labels per fiscal year. The student almost never labels a "
    "paragraph not_a_risk validly, so intro and summary paragraphs are counted under a risk "
    "category; not_a_risk attempts that broke the label rules are counted separately."
)
PEERS_METHOD = (
    "FL-M3 recommender: alpha * z(text cosine of latest-10-K Item 1A embeddings) + "
    "(1 - alpha) * z(similarity of latest-year ratio percentile ranks); top 5 of all corpus "
    "companies"
)
NO_FINANCIALS = "none of FL-M1's revenue tags is reported in a 10-K (mostly banks)"
NO_RISK = (
    "no Item 1A paragraph of at least 30 words was extracted from this company's 10-Ks "
    "(FL-M2 risk corpus; see docs/DATA.md)"
)
NO_PEERS = "no Item 1A text, so the recommender has no text vector for this company"


# ---------------------------------------------------------------- serialization


def dumps(obj) -> str:
    """The one serialization every file uses: sorted keys, no NaN, a final newline."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def slug(ticker: str) -> str:
    return ticker.lower().replace(".", "-")


def money(x) -> int | None:
    return None if x is None or not math.isfinite(float(x)) else int(round(float(x)))


def ratio(x, digits: int = 6) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else round(float(x), digits)


# ---------------------------------------------------------------- the pieces of a company page


def financial_rows(frame) -> dict[int, list[dict]]:
    """The figures' rows per CIK, sorted by fiscal year end."""
    out: dict[int, list[dict]] = defaultdict(list)
    for r in frame.sort_values(["cik", "value_date"]).to_dict("records"):
        day = r["value_date"]
        row = {"fiscal_year": int(day.year), "value_date": day.strftime("%Y-%m-%d")}
        row |= {c: money(r[c]) for c in MONEY} | {c: ratio(r[c]) for c in RATIO_COLS}
        out[int(r["cik"])].append(row)
    return dict(out)


def risk_years(records: list[dict], paragraphs) -> dict[int, list[dict]]:
    """Per CIK and fiscal year: paragraphs, valid labels per category, invalid answers and the
    not_a_risk attempts among them. Refuses if the tags don't cover the corpus exactly."""
    want = Counter(zip(paragraphs["cik"].astype(int), paragraphs["period_year"].astype(int),
                       strict=True))  # fmt: skip
    got = Counter((int(r["cik"]), int(r["period_year"])) for r in records)
    if want != got:
        diff = sorted((set(want) | set(got)) - {k for k in want if want[k] == got.get(k)})
        raise SystemExit(f"the tags don't match the corpus in {len(diff)} company-years, "
                         f"e.g. {diff[:3]}: finish or rerun app.batch_tag first")  # fmt: skip
    cells: dict[tuple[int, int], dict] = {}
    for r in records:
        cell = cells.setdefault((int(r["cik"]), int(r["period_year"])),
                                {"labeled": 0, "invalid": 0, "not_a_risk_attempts": 0,
                                 "categories": Counter()})  # fmt: skip
        if r["valid"]:
            cell["labeled"] += 1
            cell["categories"][r["category"]] += 1
        else:
            cell["invalid"] += 1
            cell["not_a_risk_attempts"] += r.get("category") == "not_a_risk"
    out: dict[int, list[dict]] = defaultdict(list)
    for (cik, year), cell in sorted(cells.items()):
        out[cik].append(
            {"fiscal_year": year, "paragraphs": want[(cik, year)], "labeled": cell["labeled"],
             "invalid": cell["invalid"], "not_a_risk_attempts": cell["not_a_risk_attempts"],
             "categories": dict(sorted(cell["categories"].items()))}
        )  # fmt: skip
    return dict(out)


def filing_lists(paragraphs) -> dict[int, list[dict]]:
    """Every 10-K of the risk corpus per CIK, with its EDGAR URL and paragraph count."""
    grouped = paragraphs.groupby(["cik", "accession"], sort=True).agg(
        period_year=("period_year", "first"), report_date=("report_date", "first"),
        n=("period_year", "size"),
    )  # fmt: skip
    out: dict[int, list[dict]] = defaultdict(list)
    for (cik, accession), g in grouped.iterrows():
        day = g["report_date"]
        out[int(cik)].append(
            {"fiscal_year": int(g["period_year"]),
             "report_date": day if isinstance(day, str) else day.strftime("%Y-%m-%d"),
             "accession": accession, "url": sec_filing_url(int(cik), accession),
             "risk_paragraphs": int(g["n"])}
        )  # fmt: skip
    return {cik: sorted(v, key=lambda f: (f["fiscal_year"], f["accession"]))
            for cik, v in out.items()}  # fmt: skip


@dataclass
class PeerInputs:
    order: list[int]  # CIKs, row/column order of the score matrices
    z_text: Any  # numpy (n, n)
    z_ratio: Any  # numpy (n, n)
    alpha: float


def peer_lists(p: PeerInputs, universe: dict[int, dict], k: int = K) -> dict[int, list[dict]]:
    """Top k other companies by the committed blend, as retrieval.peers ranks them."""
    from filinglens.retrieval.peers import top_k

    score = p.alpha * p.z_text + (1 - p.alpha) * p.z_ratio
    top = top_k(score, k)
    out = {}
    for i, cik in enumerate(p.order):
        out[cik] = [
            {"cik": p.order[j], "ticker": universe[p.order[j]]["ticker"],
             "name": universe[p.order[j]]["name"], "sector": universe[p.order[j]]["sector"],
             "score": ratio(score[i, j], 4)}
            for j in top[i]
        ]  # fmt: skip
    return out


# ---------------------------------------------------------------- documents


@dataclass
class Inputs:
    universe: Any  # DataFrame: rank, cik, ticker, name, sic, sic_description, sector
    ratios: Any  # DataFrame: annual_first_reported
    paragraphs: Any  # DataFrame: cik, period_year, accession, report_date
    records: list[dict]  # batch_tag records, one per paragraph (latest_by_key)
    peers: PeerInputs


def company_docs(inp: Inputs) -> list[dict]:
    universe = {int(r["cik"]): r for r in inp.universe.to_dict("records")}
    fin = financial_rows(inp.ratios)
    risk = risk_years(inp.records, inp.paragraphs)
    filings = filing_lists(inp.paragraphs)
    peers = peer_lists(inp.peers, universe)
    docs = []
    for cik in sorted(universe):
        u = universe[cik]
        docs.append({
            "export_version": EXPORT_VERSION, "cik": cik, "ticker": u["ticker"],
            "slug": slug(u["ticker"]), "name": u["name"], "sector": u["sector"],
            "sic": int(u["sic"]), "sic_description": u["sic_description"],
            "universe_rank": int(u["rank"]),
            "financials": {"source": FINANCIALS_SOURCE, "rows": fin.get(cik, []),
                           "missing_reason": None if cik in fin else NO_FINANCIALS},
            "risk": {"model": RISK_MODEL, "note": RISK_NOTE, "years": risk.get(cik, []),
                     "missing_reason": None if cik in risk else NO_RISK},
            "peers": {"method": PEERS_METHOD, "alpha": inp.peers.alpha,
                      "items": peers.get(cik, []),
                      "missing_reason": None if cik in peers else NO_PEERS},
            "filings": filings.get(cik, []),
        })  # fmt: skip
    return docs


def search_index(docs: list[dict]) -> dict:
    entries = []
    for d in docs:
        years = [r["fiscal_year"] for r in d["financials"]["rows"]]
        years += [y["fiscal_year"] for y in d["risk"]["years"]]
        entries.append({
            "cik": d["cik"], "ticker": d["ticker"], "slug": d["slug"], "name": d["name"],
            "sector": d["sector"], "sic_description": d["sic_description"],
            "file": f"companies/{d['cik']}.json",
            "has_financials": bool(d["financials"]["rows"]), "has_risk": bool(d["risk"]["years"]),
            "has_peers": bool(d["peers"]["items"]),
            "first_year": min(years, default=None), "last_year": max(years, default=None),
        })  # fmt: skip
    entries.sort(key=lambda e: e["ticker"])
    return {"export_version": EXPORT_VERSION, "categories": list(CATEGORIES),
            "companies": entries}  # fmt: skip


def rendered(docs: list[dict], index: dict) -> dict[str, str]:
    """Relative path -> file text, for everything the export writes."""
    files = {f"companies/{d['cik']}.json": dumps(d) for d in docs}
    files["index.json"] = dumps(index)
    return dict(sorted(files.items()))


# ---------------------------------------------------------------- validation, writing, bench


def schema_errors(docs: list[dict], index: dict, schema: dict) -> list[str]:
    """Every validation error, as "<file>: <path>: <message>" (empty = all valid)."""
    from jsonschema import Draft202012Validator

    def validator(name: str):
        return Draft202012Validator({"$defs": schema["$defs"], "$ref": f"#/$defs/{name}"})

    company, idx = validator("company"), validator("index")
    out = []
    for d in docs:
        for e in company.iter_errors(d):
            out.append(f"companies/{d['cik']}.json: {list(e.absolute_path)}: {e.message}")
    for e in idx.iter_errors(index):
        out.append(f"index.json: {list(e.absolute_path)}: {e.message}")
    return out


def write_atomically(files: dict[str, str], out: Path) -> None:
    """Write into <out>.tmp, then swap it in, so the folder is never half old, half new."""
    tmp, old = out.with_name(out.name + ".tmp"), out.with_name(out.name + ".old")
    for p in (tmp, old):
        shutil.rmtree(p, ignore_errors=True)
    for rel, text in files.items():
        path = tmp / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if out.exists():
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(files: dict[str, str]) -> str:
    """One hash for the whole export: sha256 over "<sha256>  <path>" lines, sorted by path."""
    return sha256_text("".join(f"{sha256_text(t)}  {p}\n" for p, t in sorted(files.items())))


def coverage(docs: list[dict], records: list[dict]) -> dict:
    parts = (("financials", "rows"), ("risk", "years"), ("peers", "items"))
    no = {k: sorted(d["ticker"] for d in docs if not d[k][key]) for k, key in parts}
    years = [y for d in docs for y in d["risk"]["years"]]
    return {
        "companies": len(docs),
        "with_financials": len(docs) - len(no["financials"]),
        "with_risk": len(docs) - len(no["risk"]),
        "with_peers": len(docs) - len(no["peers"]),
        "without_financials": no["financials"],
        "without_risk": no["risk"],
        "without_peers": no["peers"],
        "financial_rows": sum(len(d["financials"]["rows"]) for d in docs),
        "risk_company_years": len(years),
        "risk_paragraphs": sum(y["paragraphs"] for y in years),
        "risk_labeled": sum(y["labeled"] for y in years),
        "risk_invalid": sum(y["invalid"] for y in years),
        "risk_not_a_risk_attempts": sum(y["not_a_risk_attempts"] for y in years),
        "risk_records": len(records),
        "filings": sum(len(d["filings"]) for d in docs),
    }


def sizes(files: dict[str, str]) -> dict:
    company = sorted(len(t.encode()) for p, t in files.items() if p.startswith("companies/"))
    return {
        "files": len(files),
        "bytes_total": sum(len(t.encode()) for t in files.values()),
        "index_bytes": len(files["index.json"].encode()),
        "company_bytes_min": company[0],
        "company_bytes_median": statistics.median(company),
        "company_bytes_max": company[-1],
    }


# ---------------------------------------------------------------- loading the real inputs


def load_inputs(args: argparse.Namespace) -> tuple[Inputs, dict]:
    """Every input, plus the sha256 of each file read (for the bench record)."""
    import pandas as pd

    from filinglens.app import batch_tag
    from filinglens.retrieval import peers

    tags_dir = batch_tag.run_dir(args.build, args.prompt.read_text(), args.tags_root)
    manifest = json.loads((tags_dir / "MANIFEST.json").read_text())
    corpus_sha = sha256_file(args.corpus)
    if manifest["corpus_sha256"] != corpus_sha:
        raise SystemExit(f"{tags_dir} was tagged from another corpus version: rerun batch_tag")
    records = list(batch_tag.latest_by_key(batch_tag.read_records(tags_dir)).values())
    failed = sum(r.get("error") is not None for r in records)
    if failed:
        raise SystemExit(f"{failed} paragraphs have only failed requests: rerun batch_tag first")
    universe = pd.read_csv(args.universe)
    columns = ["cik", "period_year", "accession", "report_date"]
    paragraphs = pd.read_parquet(args.corpus, columns=columns)
    chosen = json.loads(args.peers_select.read_text())
    peer_args = argparse.Namespace(
        chunks=args.chunks,
        emb_dir=args.emb_dir,
        universe=args.universe,
        splits=args.splits,
        ratios=args.ratios,
    )
    data = peers.load_inputs(peer_args)
    if data["level"] != chosen["sic_level"]:
        raise SystemExit(f"SIC level {data['level']} != the committed {chosen['sic_level']}")
    inputs = Inputs(
        universe=universe,
        ratios=pd.read_parquet(args.figures),
        paragraphs=paragraphs,
        records=records,
        peers=PeerInputs(
            [int(c) for c in data["order"]], data["z_text"], data["z_ratio"], float(chosen["alpha"])
        ),  # fmt: skip
    )
    shas = {
        "universe": sha256_file(args.universe),
        "ratios": sha256_file(args.ratios),
        "figures": sha256_file(args.figures),
        "corpus": corpus_sha,
        "tags_manifest": sha256_file(tags_dir / "MANIFEST.json"),
        "peers_select": sha256_file(args.peers_select),
        "chunk_ids": sha256_file(args.emb_dir / "chunk_ids.txt"),
        "schema": sha256_file(SCHEMA),
    }
    return inputs, {"tags_dir": str(tags_dir), "sha256": shas}


def build_once(args: argparse.Namespace) -> tuple[list[dict], dict, dict[str, str], Inputs, dict]:
    inputs, meta = load_inputs(args)
    docs = company_docs(inputs)
    index = search_index(docs)
    return docs, index, rendered(docs, index), inputs, meta


def cmd_build(args: argparse.Namespace, command: str) -> dict:
    docs, index, files, inputs, meta = build_once(args)
    _, _, again, _, _ = build_once(args)  # the whole pipeline again, from the files on disk
    identical = files == again
    if not identical:
        changed = sorted(p for p in files if files[p] != again.get(p))
        raise SystemExit(f"two builds differ in {len(changed)} files, e.g. {changed[:3]}")
    errors = schema_errors(docs, index, json.loads(SCHEMA.read_text()))
    if errors:
        raise SystemExit(f"{len(errors)} schema errors, nothing written; first: {errors[:3]}")
    write_atomically(files, args.out)
    on_disk = {p: (args.out / p).read_text(encoding="utf-8") for p in files}
    record = {
        "command": command,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "out": str(args.out),
        "export_version": EXPORT_VERSION,
        "inputs": meta,
        "rebuild_identical": identical,
        "written_equals_built": on_disk == files,
        "schema_errors": 0,
        "digest": digest(files),
        **sizes(files),
        "coverage": coverage(docs, inputs.records),
        "files_sha256": {p: sha256_text(t) for p, t in files.items()},
    }
    args.bench.parent.mkdir(parents=True, exist_ok=True)
    args.bench.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> None:
    from filinglens.retrieval.config import CHUNKS, EMB_DIR

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build twice, validate, write, record bench/export.json")
    b.add_argument("--out", type=Path, default=OUT)
    b.add_argument("--bench", type=Path, default=Path("bench/export.json"))
    b.add_argument("--universe", type=Path, default=UNIVERSE)
    b.add_argument("--ratios", type=Path, default=RATIOS)
    b.add_argument("--figures", type=Path, default=FIGURES)
    b.add_argument("--corpus", type=Path, default=CORPUS)
    b.add_argument("--peers-select", type=Path, default=PEERS_SELECT)
    b.add_argument("--splits", type=Path, default=Path("gold/splits.csv"))
    b.add_argument("--chunks", type=Path, default=CHUNKS)
    b.add_argument("--emb-dir", type=Path, default=EMB_DIR)
    b.add_argument("--prompt", type=Path, default=PROMPT)
    b.add_argument("--build", default=BUILD)
    b.add_argument("--tags-root", type=Path, default=Path("data/interim/app/risk_tags"))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    command = " ".join(["uv run python -m filinglens.app.export", *map(shlex.quote, argv)])
    record = cmd_build(args, command)
    print(json.dumps({k: v for k, v in record.items() if k != "files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
