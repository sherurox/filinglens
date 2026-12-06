"""Tests for filinglens.eval.agreement (FL-M8 T6, hand-written).

HAND-WRITTEN PIECE: Claude wrote the test names and TODOs and a fill-in-the-blank walkthrough;
the author wrote the assertions and worked out every expected value by hand (comments below).
Cross-checked against scikit-learn's cohen_kappa_score on random cases (FL-M8 T6 review).
"""

import pytest

from filinglens.eval.agreement import cohen_kappa, observed_agreement


def test_observed_agreement_counts_matches():
    assert observed_agreement(["a", "b", "c", "d"], ["a", "b", "c", "x"]) == 0.75
    assert observed_agreement([1, 2, 3], [1, 2, 3]) == 1.0


def test_perfect_agreement_gives_kappa_one():
    x = [1, 2, 3, 1]
    assert cohen_kappa(x, x) == pytest.approx(1.0)
    assert cohen_kappa(x, x, weights="quadratic") == pytest.approx(1.0)


def test_two_by_two_example_by_hand():
    a = ["yes"] * 5 + ["no"] * 5
    b = ["yes"] * 4 + ["no"] * 1 + ["yes"] * 1 + ["no"] * 4
    # p_o = (4 + 4) / 10 = 0.8; yes share 0.5 for both -> p_e = 0.25 + 0.25 = 0.5
    # kappa = (0.8 - 0.5) / (1 - 0.5) = 0.6
    assert observed_agreement(a, b) == pytest.approx(0.8)
    assert cohen_kappa(a, b) == pytest.approx(0.6)


def test_agreement_no_better_than_chance_gives_zero():
    a = ["x", "x", "y", "y"]
    b = ["x", "y", "x", "y"]
    # p_o = 0.5; both split 50/50 -> p_e = 0.5; kappa = 0
    assert cohen_kappa(a, b) == pytest.approx(0.0)


def test_quadratic_weights_treat_near_misses_as_partial():
    a = [1, 2, 2, 3]
    b1 = [2, 1, 2, 3]
    a2 = [1, 3, 2, 2]
    b2 = [3, 1, 2, 2]
    # expected = [[.25, .5, .25], [.5, 1, .5], [.25, .5, .25]]
    # den = 2*(.25*.5) + 2*(1*.25) + 2*(.25*.5) = 1.0
    # pair 1: num = .25 + .25 = 0.5 -> kappa = 0.5
    # pair 2: num = 1 + 1 = 2.0     -> kappa = -1.0
    assert cohen_kappa(a, b1, weights="quadratic") == pytest.approx(0.5)
    assert cohen_kappa(a2, b2, weights="quadratic") == pytest.approx(-1.0)
    assert cohen_kappa(a, b1, weights="quadratic") > cohen_kappa(a2, b2, weights="quadratic")


def test_unweighted_equals_the_p_o_p_e_formula():
    a = ["x", "x", "y", "z", "z", "y"]
    b = ["x", "y", "y", "z", "x", "y"]
    # p_o = 4/6; a: x,y,z = 2/6 each; b: x 2/6, y 3/6, z 1/6
    # p_e = (2*2 + 2*3 + 2*1) / 36 = 1/3  -> kappa = 0.5
    p_o, p_e = 4 / 6, 1 / 3
    assert cohen_kappa(a, b) == pytest.approx((p_o - p_e) / (1 - p_e))


def test_kappa_undefined_returns_none():
    assert cohen_kappa(["s"] * 5, ["s"] * 5) is None
    assert cohen_kappa(["s"] * 5, ["s"] * 5, weights="quadratic") is None
    assert cohen_kappa([2], [2]) is None


def test_labels_argument_orders_and_restricts():
    a, b = [1, 2, 2, 1], [1, 2, 1, 1]
    assert cohen_kappa(a, b, labels=[1, 2, 3]) == pytest.approx(cohen_kappa(a, b))
    with pytest.raises(ValueError):
        cohen_kappa(a, b, labels=[1, 3])


def test_bad_inputs_raise_value_error():
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    with pytest.raises(ValueError):
        observed_agreement([1, None], [1, 2])
    with pytest.raises(ValueError):
        cohen_kappa([1], [1], weights="cubic")
