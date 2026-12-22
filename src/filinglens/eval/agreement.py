"""Agreement between two labelers: observed agreement and Cohen's kappa (FL-M8 T6).

HAND-WRITTEN PIECE (FL-M8 live-coding practice). Claude wrote the skeleton (docstrings,
signatures, TODOs) and a fill-in-the-blank walkthrough; the author wrote the function bodies.
Review change by Claude: zip(..., strict=True), the repo's bugbear rule B905.
Used by the re-label report (bench/m8_relabel_rule.json, "metrics"): intra-rater kappa
(pass 1 vs pass 2) and hand-vs-silver kappa, for category (unweighted) and severity
(unweighted and quadratic).

Background (what you are implementing):
- Two labelers each gave one label to the same n items: a[i] and b[i].
- Observed agreement p_o = share of items where a[i] == b[i].
- Chance agreement p_e = the agreement you'd expect if each labeler kept their own label
  frequencies but labeled at random: sum over labels L of (share of a that is L) * (share of b
  that is L).
- Cohen's kappa = (p_o - p_e) / (1 - p_e): 1 = perfect, 0 = no better than chance, < 0 = worse.
  When p_e == 1 (both labelers used one and the same label for everything) kappa is undefined:
  return None, never a number.
- Weighted kappa (for ordered labels such as severity 1 < 2 < 3) counts a near miss as a partial
  disagreement. With the k labels in order and i, j their positions (0 .. k-1), the
  disagreement weight is
      unweighted:  d[i][j] = 0 if i == j else 1
      linear:      d[i][j] = |i - j| / (k - 1)
      quadratic:   d[i][j] = ((i - j) / (k - 1)) ** 2
  and kappa = 1 - (sum of d * observed counts) / (sum of d * expected counts), where
      observed[i][j] = number of items with a == labels[i] and b == labels[j]
      expected[i][j] = (row total i) * (column total j) / n
  With the unweighted d this gives exactly (p_o - p_e) / (1 - p_e): a good test.
  If the denominator is 0, return None.

Rules for both functions:
- a and b are sequences of the same length n >= 1; otherwise raise ValueError (say why).
- Labels are any hashable values (strings, ints). None is not allowed as a label: raise ValueError.
- labels: if given, the full ordered label set; every value in a and b must be in it (else
  ValueError). If not given, use the union of the values in a and b, sorted.
- No numpy needed; plain Python is fine (n is 33 here). numpy is allowed if you prefer.
- Return plain Python floats (not numpy types), unrounded.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

WEIGHTS = (None, "linear", "quadratic")


def _check(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    """Raise ValueError unless a and b are equal-length, non-empty and free of None."""
    if len(a) != len(b):
        raise ValueError(f"a and b differ in length: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("a and b are empty: need at least one item")
    if any(x is None for x in list(a) + list(b)):
        raise ValueError("None is not a valid label")


def observed_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items on which the two labelers gave the same label (0.0 .. 1.0)."""
    _check(a, b)
    same = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    return same / len(a)


def cohen_kappa(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
    weights: str | None = None,
) -> float | None:
    """Cohen's kappa for two labelers; weights None, "linear" or "quadratic".

    Returns None when kappa is undefined (expected disagreement 0, e.g. both labelers used a
    single, identical label for every item).
    """
    _check(a, b)
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}")

    seen = set(a) | set(b)
    if labels is None:
        labels = sorted(seen)  # type: ignore[type-var]  # labels of one sortable kind
    else:
        labels = list(labels)
        if len(set(labels)) != len(labels):
            raise ValueError("labels contains duplicates")
        missing = seen - set(labels)
        if missing:
            raise ValueError(f"values not in labels: {sorted(missing, key=str)}")
    k = len(labels)
    n = len(a)
    index = {label: i for i, label in enumerate(labels)}

    observed = [[0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        observed[index[x]][index[y]] += 1

    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    expected = [[row[i] * col[j] / n for j in range(k)] for i in range(k)]

    def d(i: int, j: int) -> float:
        if i == j:
            return 0.0
        if weights is None:
            return 1.0
        if weights == "linear":
            return abs(i - j) / (k - 1)
        return ((i - j) / (k - 1)) ** 2

    num = sum(d(i, j) * observed[i][j] for i in range(k) for j in range(k))
    den = sum(d(i, j) * expected[i][j] for i in range(k) for j in range(k))
    if den == 0:
        return None
    return float(1 - num / den)
