"""slice_gap(): slice minus rest in macro-F1, with a bootstrap interval (FL-M7 T3).

Hand-written by me (FL-M7 live-coding piece), with eval/slices.py.

Goes in the repo at: tests/test_eval_slices.py
Run: uv run pytest -q tests/test_eval_slices.py

Use a small n_boot (100-300) in tests so they run in about a second; fairness.py uses 2000.
Replace every pytest.fail("TODO ...") with real assertions.
"""

import pytest

from filinglens.eval.slices import side_f1, slice_gap  # noqa: F401

LABELS = ["cyber", "macro", "people", "regulatory"]


def test_a_perfect_slice_against_an_all_wrong_rest():
    # TODO A. Build ~6 rows: 4 in the slice, all predicted right (use 2 categories);
    #         2 in the rest, all predicted wrong (gold "people", predicted something else).
    #         Every resample of the slice is still perfect (F1 1.0) and every resample of the
    #         rest still all wrong (F1 0.0), so assert the result is exactly (1.0, 1.0, 1.0).
    gold = ["cyber", "macro", "cyber", "macro", "people", "people"]
    pred = ["cyber", "macro", "cyber", "macro", "cyber", "invalid"]
    inside = [True, True, True, True, False, False]
    assert slice_gap(gold, pred, inside, LABELS, n_boot=200, seed=0) == (1.0, 1.0, 1.0)


def test_absent_categories_do_not_count_as_zero():
    # TODO B. side_f1(["cyber"] * 3, ["cyber"] * 3, LABELS) == 1.0  (not 1 / len(LABELS) = 0.25)
    # TODO C. A category that is only predicted still counts: gold ["cyber", "cyber"],
    #         pred ["cyber", "macro"] -> cyber F1 = 2/3, macro F1 = 0 -> mean 1/3.
    #         Use pytest.approx for float comparisons.
    assert side_f1(["cyber"] * 3, ["cyber"] * 3, LABELS) == pytest.approx(1.0)
    assert side_f1(["cyber", "cyber"], ["cyber", "macro"], LABELS) == pytest.approx(1 / 3)


def test_invalid_is_wrong_but_never_a_label():
    # TODO D. gold ["cyber", "cyber"], pred ["cyber", "invalid"]: cyber precision 1, recall 1/2,
    #         F1 2/3, and no extra F1 = 0 term for "invalid" -> exactly 2/3 (pytest.approx).
    # TODO E. gold ["cyber"], pred ["invalid"] -> 0.0.
    assert side_f1(["cyber", "cyber"], ["cyber", "invalid"], LABELS) == pytest.approx(2 / 3)
    assert side_f1(["cyber"], ["invalid"], LABELS) == 0.0


def rows():
    # TODO F. Return (gold, pred, inside) for ~16 rows mixing right, wrong and "invalid"
    #         predictions over 3-4 categories, with about a third of the rows in the slice
    #         (e.g. inside = [i % 3 == 0 for i in range(n)]). Reused by the next two tests.
    # one line = one round of the four categories
    # fmt: off
    gold = [
        "cyber", "macro", "people", "regulatory",
        "cyber", "macro", "people", "regulatory",
        "cyber", "macro", "people", "regulatory",
        "cyber", "macro", "people", "regulatory",
    ]
    pred = [
        "cyber", "macro", "people", "invalid",
        "macro", "macro", "cyber", "regulatory",
        "cyber", "invalid", "people", "people",
        "cyber", "macro", "regulatory", "regulatory",
    ]
    # fmt: on
    inside = [i % 3 == 0 for i in range(len(gold))]
    return gold, pred, inside


def test_negating_the_slice_negates_the_gap():
    # TODO G. gap from slice_gap(gold, pred, inside, ...) and from the negated mask
    #         [not x for x in inside]: assert flipped_gap == -gap (exact: both are the same
    #         two F1 numbers subtracted in the other order, then rounded).
    # TODO H. Assert each gap lies inside its own interval (low <= gap <= high).
    #         Don't assert the intervals mirror exactly: the draws come in a fixed order
    #         (slice first, then rest), so swapping the sides changes which draws go where.
    gold, pred, inside = rows()
    flipped = [not x for x in inside]
    gap, low, high = slice_gap(gold, pred, inside, LABELS, n_boot=200, seed=0)
    f_gap, f_low, f_high = slice_gap(gold, pred, flipped, LABELS, n_boot=200, seed=0)
    assert f_gap == -gap
    assert low <= gap <= high
    assert f_low <= f_gap <= f_high


def test_same_seed_same_result_and_the_gap_never_depends_on_the_seed():
    # TODO I. Two calls with seed=1 return identical tuples.
    # TODO J. A call with seed=2 has the same gap (index 0): only the interval is random.
    gold, pred, inside = rows()
    first = slice_gap(gold, pred, inside, LABELS, n_boot=200, seed=1)
    second = slice_gap(gold, pred, inside, LABELS, n_boot=200, seed=1)
    other = slice_gap(gold, pred, inside, LABELS, n_boot=200, seed=2)
    assert first == second
    assert other[0] == first[0]


@pytest.mark.parametrize(
    "gold, pred, inside, n_boot",
    [
        # TODO K. Four cases, one per line, each with a comment:
        #   lengths differ; empty slice (all False); empty rest (all True); n_boot = 0
        (["cyber", "macro"], ["cyber"], [True, False], 100),  # lengths differ (pred is short)
        (["cyber", "macro"], ["cyber", "macro"], [False, False], 100),  # empty slice
        (["cyber", "macro"], ["cyber", "macro"], [True, True], 100),  # empty rest
        (["cyber", "macro"], ["cyber", "macro"], [True, False], 0),  # n_boot = 0
    ],
    ids=["lengths-differ", "empty-slice", "empty-rest", "n_boot-zero"],
)
def test_bad_inputs_raise(gold, pred, inside, n_boot):
    # TODO L. with pytest.raises(ValueError): slice_gap(gold, pred, inside, LABELS, n_boot=n_boot)
    with pytest.raises(ValueError):
        slice_gap(gold, pred, inside, LABELS, n_boot=n_boot)
