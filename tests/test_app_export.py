"""Explorer export: company documents, coverage guards, determinism and the schema (FL-M9 T4).

Small hand-made inputs stand in for the universe, annual_ratios, the risk corpus, the batch tags
and the peer score matrices, so these run without data/ or a GPU.
"""

import json
import math
import random

import numpy as np
import pandas as pd
import pytest

from filinglens.app import export
from filinglens.app.export import (
    Inputs,
    PeerInputs,
    company_docs,
    digest,
    dumps,
    filing_lists,
    financial_rows,
    peer_lists,
    rendered,
    risk_years,
    schema_errors,
    search_index,
    write_atomically,
)

SCHEMA = json.loads(export.SCHEMA.read_text())
NAN = float("nan")


def universe():
    rows = [  # rank, cik, ticker, name, sic, sic_description, sector
        (1, 10, "AAA", "Alpha Inc", 3571, "Electronic Computers", "manufacturing"),
        (2, 20, "BRK-B", "Berkshire", 6331, "Fire, Marine & Casualty Insurance", "finance"),
        (3, 30, "CCC", "Gamma Bank", 6021, "National Commercial Banks", "finance"),
        (4, 40, "DDD", "Delta Corp", 4911, "Electric Services", "transport_utilities"),
    ]
    cols = ["rank", "cik", "ticker", "name", "sic", "sic_description", "sector"]
    return pd.DataFrame(rows, columns=cols)


def ratios():  # CCC (a bank) has no row, as in annual_ratios
    base = {c: 1.0e9 for c in export.MONEY} | {c: 0.1 for c in export.RATIO_COLS}
    rows = [
        {"cik": 10, "value_date": pd.Timestamp("2024-09-28")} | base | {"revenue": 391035000000.4},
        {"cik": 10, "value_date": pd.Timestamp("2023-09-30")} | base | {"liabilities": NAN},
        {"cik": 20, "value_date": pd.Timestamp("2024-12-31")} | base | {"net_margin": 0.12345678},
        {"cik": 40, "value_date": pd.Timestamp("2024-12-31")} | base,
    ]
    return pd.DataFrame(rows)


def paragraphs():  # DDD has no Item 1A paragraph (like WFC, BNS ...)
    rows = []
    for cik, year, acc, n in ((10, 2023, "0000000010-23-000001", 2),
                              (10, 2024, "0000000010-24-000001", 3),
                              (20, 2024, "0000000020-25-000004", 2),
                              (30, 2024, "0000000030-25-000009", 1)):  # fmt: skip
        rows += [{"cik": cik, "period_year": year, "accession": acc,
                  "report_date": f"{year}-12-31"}] * n  # fmt: skip
    return pd.DataFrame(rows)


def records():
    out = []
    labels = {(10, 2023): ["macro_market", "people"],
              (10, 2024): ["macro_market", "macro_market", None],
              (20, 2024): ["regulatory_legal", "BROKEN_JSON"],
              (30, 2024): ["financial_capital"]}  # fmt: skip
    for (cik, year), cats in labels.items():
        for i, cat in enumerate(cats):
            rec = {"key": f"{cik}-{year}-{i}", "cik": cik, "period_year": year, "error": None}
            if cat is None:  # a not_a_risk attempt that broke the rules
                rec |= {"valid": False, "category": "not_a_risk"}
            elif cat == "BROKEN_JSON":  # invalid JSON: no category at all
                rec |= {"valid": False}
            else:
                rec |= {"valid": True, "category": cat}
            out.append(rec)
    return out


def peer_inputs(alpha=0.9):
    order = [10, 20, 30]  # DDD has no text, so it isn't in the recommender
    z_text = np.array([[0, 2.0, 1.0], [2.0, 0, 0.5], [1.0, 0.5, 0]])
    z_ratio = np.array([[0, -1.0, 3.0], [-1.0, 0, 0.0], [3.0, 0.0, 0]])
    return PeerInputs(order, z_text, z_ratio, alpha)


def inputs(**kw):
    base = dict(universe=universe(), ratios=ratios(), paragraphs=paragraphs(), records=records(),
                peers=peer_inputs())  # fmt: skip
    return Inputs(**(base | kw))


def by_ticker(docs):
    return {d["ticker"]: d for d in docs}


def test_every_universe_company_gets_a_page_and_gaps_say_why():
    docs = by_ticker(company_docs(inputs()))
    assert sorted(docs) == ["AAA", "BRK-B", "CCC", "DDD"]
    assert docs["CCC"]["financials"] == {"source": export.FINANCIALS_SOURCE, "rows": [],
                                         "missing_reason": export.NO_FINANCIALS}  # fmt: skip
    assert docs["DDD"]["risk"]["years"] == [] and docs["DDD"]["risk"]["missing_reason"]
    assert docs["DDD"]["peers"]["items"] == [] and docs["DDD"]["peers"]["missing_reason"]
    assert docs["DDD"]["filings"] == []
    assert docs["AAA"]["financials"]["missing_reason"] is None
    assert docs["BRK-B"]["slug"] == "brk-b" and docs["AAA"]["universe_rank"] == 1


def test_risk_counts_only_valid_labels_and_keeps_invalid_apart():
    years = risk_years(records(), paragraphs())
    assert years[10] == [
        {"fiscal_year": 2023, "paragraphs": 2, "labeled": 2, "invalid": 0,
         "not_a_risk_attempts": 0, "categories": {"macro_market": 1, "people": 1}},
        {"fiscal_year": 2024, "paragraphs": 3, "labeled": 2, "invalid": 1,
         "not_a_risk_attempts": 1, "categories": {"macro_market": 2}},
    ]  # fmt: skip
    [brk] = years[20]
    assert brk["invalid"] == 1 and brk["not_a_risk_attempts"] == 0  # broken JSON: no category
    assert all(y["labeled"] + y["invalid"] == y["paragraphs"] for v in years.values() for y in v)


def test_risk_refuses_tags_that_dont_cover_the_corpus():
    with pytest.raises(SystemExit, match="don't match the corpus in 1 company-years"):
        risk_years(records()[1:], paragraphs())  # one paragraph of AAA 2023 untagged
    extra = records() + [{"key": "x", "cik": 99, "period_year": 2024, "valid": True,
                          "category": "people", "error": None}]  # fmt: skip
    with pytest.raises(SystemExit, match="don't match the corpus"):
        risk_years(extra, paragraphs())


def test_financial_rows_round_and_turn_nan_into_null():
    rows = financial_rows(ratios())
    first, second = rows[10]  # sorted by fiscal year end
    assert (first["fiscal_year"], first["value_date"]) == (2023, "2023-09-30")
    assert first["liabilities"] is None and second["revenue"] == 391035000000
    assert rows[20][0]["net_margin"] == 0.123457 and 30 not in rows


def test_filings_link_to_edgar_and_count_paragraphs():
    f = filing_lists(paragraphs())
    assert [x["fiscal_year"] for x in f[10]] == [2023, 2024]
    assert f[10][1] == {"fiscal_year": 2024, "report_date": "2024-12-31",
                        "accession": "0000000010-24-000001",
                        "url": "https://www.sec.gov/Archives/edgar/data/10/000000001024000001/"
                               "0000000010-24-000001-index.htm",
                        "risk_paragraphs": 3}  # fmt: skip


def test_peers_follow_the_committed_blend_and_never_include_self():
    u = {int(r["cik"]): r for r in universe().to_dict("records")}
    text_heavy = peer_lists(peer_inputs(alpha=1.0), u, k=2)
    assert [p["ticker"] for p in text_heavy[10]] == ["BRK-B", "CCC"]  # text: 2.0 > 1.0
    ratio_heavy = peer_lists(peer_inputs(alpha=0.0), u, k=2)
    assert [p["ticker"] for p in ratio_heavy[10]] == ["CCC", "BRK-B"]  # ratios: 3.0 > -1.0
    blended = peer_lists(peer_inputs(alpha=0.9), u, k=1)
    assert blended[10][0] == {"cik": 20, "ticker": "BRK-B", "name": "Berkshire",
                              "sector": "finance", "score": 1.7}  # 0.9*2 + 0.1*-1 # fmt: skip
    assert all(p["cik"] != cik for cik, ps in blended.items() for p in ps)


def test_output_is_byte_identical_whatever_the_input_order():
    first = rendered(*_docs_and_index(inputs()))
    shuffled = inputs(universe=universe().sample(frac=1, random_state=3),
                      ratios=ratios().sample(frac=1, random_state=4),
                      paragraphs=paragraphs().sample(frac=1, random_state=5),
                      records=random.Random(6).sample(records(), len(records())))  # fmt: skip
    assert rendered(*_docs_and_index(shuffled)) == first
    assert sorted(first) == ["companies/10.json", "companies/20.json", "companies/30.json",
                             "companies/40.json", "index.json"]  # fmt: skip


def _docs_and_index(inp):
    docs = company_docs(inp)
    return docs, search_index(docs)


def test_dumps_sorts_keys_and_refuses_nan():
    assert dumps({"b": 1, "a": [2]}) == '{\n "a": [\n  2\n ],\n "b": 1\n}\n'
    with pytest.raises(ValueError):
        dumps({"x": math.nan})


def test_every_file_validates_and_a_broken_one_is_reported():
    docs, index = _docs_and_index(inputs())
    assert schema_errors(docs, index, SCHEMA) == []
    docs[0]["sector"] = "banking"
    docs[1]["risk"]["years"][0]["categories"]["made_up"] = 3
    del index["companies"][0]["file"]
    errors = schema_errors(docs, index, SCHEMA)
    assert len(errors) == 3
    assert errors[0].startswith("companies/10.json: ['sector']")
    assert any("made_up" in e for e in errors) and errors[-1].startswith("index.json")


def test_index_is_sorted_by_ticker_and_says_what_each_page_has():
    _, index = _docs_and_index(inputs())
    entries = {e["ticker"]: e for e in index["companies"]}
    assert [e["ticker"] for e in index["companies"]] == ["AAA", "BRK-B", "CCC", "DDD"]
    assert entries["CCC"]["has_financials"] is False and entries["CCC"]["has_risk"] is True
    assert entries["DDD"]["has_risk"] is entries["DDD"]["has_peers"] is False
    assert (entries["AAA"]["first_year"], entries["AAA"]["last_year"]) == (2023, 2024)
    assert entries["AAA"]["file"] == "companies/10.json"
    assert "not_a_risk" not in index["categories"] and len(index["categories"]) == 11


def test_write_swaps_the_folder_and_drops_stale_files(tmp_path):
    out = tmp_path / "export"
    write_atomically({"index.json": "1\n", "companies/1.json": "a\n", "companies/2.json": "b\n"},
                     out)  # fmt: skip
    write_atomically({"index.json": "2\n", "companies/1.json": "a\n"}, out)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.json")) == [
        "companies/1.json", "index.json"]  # fmt: skip
    assert (out / "index.json").read_text() == "2\n"
    assert not (tmp_path / "export.tmp").exists() and not (tmp_path / "export.old").exists()


def test_digest_changes_with_any_file():
    files = {"index.json": "1\n", "companies/1.json": "a\n"}
    assert digest(files) == digest(dict(reversed(list(files.items()))))
    assert digest(files) != digest(files | {"companies/1.json": "b\n"})


def test_coverage_and_sizes_summarize_the_export():
    docs, index = _docs_and_index(inputs())
    cov = export.coverage(docs, records())
    assert cov["without_financials"] == ["CCC"] and cov["without_risk"] == ["DDD"]
    assert cov["risk_paragraphs"] == 8 == cov["risk_records"]
    assert (cov["risk_labeled"], cov["risk_invalid"], cov["risk_not_a_risk_attempts"]) == (6, 2, 1)
    s = export.sizes(rendered(docs, index))
    assert s["files"] == 5 and s["company_bytes_min"] <= s["company_bytes_median"]
