"""Site gallery: the join of answers, scored sheet and run totals, and its refusals (FL-M9 T12)."""

import copy

import pytest

from filinglens.app.gallery import citations, gallery, numbered

URL = "https://www.sec.gov/Archives/edgar/data/10/x/y-index.htm"


def record(qid="test-001", status="answered", text="Up 5% [F2][F10]. Same risk [2]."):
    return {
        "qid": qid,
        "status": status,
        "answer": text if status == "answered" else None,
        "last_draft": text,
        "problems": [] if status == "answered" else ["no citation: 'Same risk.'"],
        "citations": {"F10": {"2024": None}, "F2": {"2024": URL}, "2": {"2024": URL, "2019": URL}},
        "excerpts": "[1] AAA 10-K. First.\n\nStill the first.\n\n[2] AAA 10-K. Second.",
        "figure_lines": ["[F2] AAA revenue $5.", "[F10] AAA growth: not available."],
    }


def scored(rec, **over):
    text = rec["answer"] or rec["last_draft"]
    row = {"qid": rec["qid"], "template": "growth", "answerable": "True", "question": "Q?"}
    row |= {"status": rec["status"], "answer": text, "note": ""}
    return row | {f"R{i}": "1" for i in range(1, 6)} | over


def inputs():
    recs = [record("test-002", "blocked"), record()]
    sheet = [scored(recs[1]), scored(recs[0], R1="0", R2="0")]
    status = {"answered": 1, "blocked": 1}
    return recs, sheet, {"questions": 2, "status": status, "finished_utc": "t"}


def test_joins_in_question_order_and_keeps_a_blocked_answer_blocked():
    doc = gallery(*inputs())
    first, second = doc["questions"]
    assert [first["qid"], second["qid"]] == ["test-001", "test-002"]
    assert first["success"] and not second["success"]
    assert second["status"] == "blocked" and second["problems"] and second["text"]
    assert second["rubric"] == {"R1": False, "R2": False, "R3": True, "R4": True, "R5": True}


def test_citations_keep_text_and_links_in_reading_order():
    out = citations(record())
    assert [c["tag"] for c in out] == ["2", "F2", "F10"]  # excerpts first, F10 after F2
    assert out[0]["text"] == "AAA 10-K. Second."
    assert [x["fiscal_year"] for x in out[0]["links"]] == [2019, 2024]
    assert out[2]["links"] == []  # a figure the data lacks has no filing URL


def test_an_excerpt_keeps_its_inner_paragraphs():
    rec = record() | {"citations": {"1": {"2024": URL}}}
    assert citations(rec)[0]["text"] == "AAA 10-K. First.\n\nStill the first."
    assert numbered(["no tag"]) == {}


def test_a_citation_without_its_source_is_refused():
    rec = record() | {"citations": {"7": {"2024": URL}}}
    with pytest.raises(ValueError, match=r"\[7\] is cited"):
        citations(rec)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda a, s, r: a.pop(), "differ"),
        (lambda a, s, r: s[0].update(answer="another run"), "different answer"),
        (lambda a, s, r: s[0].update(R4=""), "R4 isn't scored"),
        (lambda a, s, r: r.update(questions=3), "the run has 3"),
        (lambda a, s, r: r.update(status={"answered": 2}), "the run has 2"),
        (lambda a, s, r: a.append(copy.deepcopy(a[0])), "twice"),
    ],
)
def test_records_that_disagree_are_refused(change, reason):
    answers, sheet, run = inputs()
    change(answers, sheet, run)
    with pytest.raises(ValueError, match=reason):
        gallery(answers, sheet, run)
