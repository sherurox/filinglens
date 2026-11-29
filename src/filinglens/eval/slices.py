"""Gap between a slice and the rest, with a bootstrap interval (FL-M7 T3).

Hand-written by me (FL-M7 live-coding piece). eval/fairness.py calls slice_gap() for each sector
and each company-size tercile of the FL-M4 student's predictions:

    gap, low, high = slice_gap(gold, pred, inside, RISK_CATEGORIES, 2000, 0)

and tests/test_eval_fairness.py checks that the gap equals fairness.present_macro_f1(slice) minus
fairness.present_macro_f1(rest), so rule 1 below must match that function.

Goes in the repo at: src/filinglens/eval/slices.py
"""

from __future__ import annotations

import numpy as np  # noqa: F401  (you'll need it: default_rng, integers, percentile, boolean masks)

from filinglens.extract.fields import macro_f1  # noqa: F401  (sklearn f1_score, average="macro")


def side_f1(gold, pred, labels: list[str]) -> float:
    """Macro-F1 of one side (the slice, or the rest), over the labels present on that side.

    gold, pred: sequences of category strings (lists or numpy object arrays) of equal length
    labels:     the allowed categories (RISK_CATEGORIES); "invalid" is never one of them

    Why this exists: extract.fields.macro_f1(gold, pred, labels) averages over EVERY label you
    pass, and sklearn gives a label that appears in neither gold nor pred an F1 of 0
    (zero_division=0). A finance slice of 11 rows that covers 5 of the categories could then
    never score above about half, however good the model is.

    TODO 1. Build the set of categories seen on this side: everything in gold, plus everything
            in pred. (A category that is only predicted, never gold, is a false positive; it
            must still count, with F1 0.)
    TODO 2. Keep only the entries of `labels` that are in that set, in the order of `labels`
            (call it `present`). "invalid" drops out here by itself, because it isn't in
            `labels`.
    TODO 3. If `present` is empty, return 0.0 (can't happen with real gold rows, which always
            hold a risk category, but don't let sklearn see an empty label list).
    TODO 4. Return macro_f1(list(gold), list(pred), present). Convert to list: macro_f1 is
            happy with lists; numpy object arrays from the bootstrap work too, but lists are
            the documented input.
    """
    seen = set(gold) | set(pred)
    present = [c for c in labels if c in seen]
    if not present:
        return 0.0
    return macro_f1(list(gold), list(pred), present)


def slice_gap(
    gold: list[str],
    pred: list[str],
    in_slice: list[bool],
    labels: list[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Macro-F1 of the rows in a slice minus macro-F1 of the other rows, with a 95% bootstrap CI.

    gold:     per-row silver category
    pred:     per-row predicted category; "invalid" for a rule-breaking answer (always wrong)
    in_slice: per-row True for rows in the slice (e.g. sector == "finance"), False for the rest
    labels:   the categories macro-F1 may average over (extract.fields.RISK_CATEGORIES)
    Returns (gap, low, high), each a plain float rounded to 4 decimals.

    Rules:
    1. Each side's macro-F1 averages only over the labels that occur on that side (side_f1).
    2. Bootstrap: resample each side on its own, keeping its size.
    3. Bad input raises ValueError.

    TODO 5. Validate, in this order, each with a message that names the problem and the values:
            a. len(gold), len(pred), len(in_slice) not all equal -> ValueError
            b. n_boot < 1 -> ValueError
            (the empty-side check comes after the split in TODO 6)
    TODO 6. Split into the two sides:
            - mask = np.asarray(in_slice, dtype=bool)
            - g = np.asarray(gold, dtype=object), p = np.asarray(pred, dtype=object)
              (dtype=object keeps the strings as Python strings, not fixed-width numpy ones)
            - slice side: g[mask], p[mask]; rest: g[~mask], p[~mask]
            - if either side has 0 rows -> ValueError ("both sides need rows: slice n, rest m")
    TODO 7. The observed gap: side_f1(slice) - side_f1(rest).
    TODO 8. The bootstrap, exactly in this order (tests check reproducibility with a seed, and
            fairness.py's test compares your numbers with a second call):
            - rng = np.random.default_rng(seed), created ONCE, before the loop
            - repeat n_boot times:
                i = rng.integers(0, n_slice, n_slice)   # draw the slice rows FIRST
                o = rng.integers(0, n_rest, n_rest)     # then the rest rows
                gaps[b] = side_f1(slice[i]) - side_f1(rest[o])
              (rule 1 is applied to each resample: a category can drop out of a resample)
            - low, high = np.percentile(gaps, [2.5, 97.5])
            Why each side on its own: the two groups are fixed by the slice definition, so a
            resample keeps their sizes; drawing from the pooled rows could give a resample with
            0 slice rows.
    TODO 9. Return (round(float(gap), 4), round(float(low), 4), round(float(high), 4)).
            float() first: np.float64 would round fine, but the JSON report should hold plain
            floats.

    Cost to know for review: each resample calls sklearn twice, so 2000 resamples x 10 slices
    is 40,000 f1_score calls (about a minute on the test split). Fine here; a vectorized
    confusion-matrix version would be the speed-up if it mattered (LATER, not now).
    """
    # 5. Validate.
    if not (len(gold) == len(pred) == len(in_slice)):
        raise ValueError(
            f"gold, pred and in_slice must have the same length: "
            f"got {len(gold)}, {len(pred)}, {len(in_slice)}"
        )
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")

    # 6. Split into the two sides.
    mask = np.asarray(in_slice, dtype=bool)
    g = np.asarray(gold, dtype=object)
    p = np.asarray(pred, dtype=object)
    g_in, p_in = g[mask], p[mask]
    g_out, p_out = g[~mask], p[~mask]
    n_slice, n_rest = len(g_in), len(g_out)
    if n_slice == 0 or n_rest == 0:
        raise ValueError(f"both sides need rows: slice {n_slice}, rest {n_rest}")

    # 7. Observed gap.
    gap = side_f1(g_in, p_in, labels) - side_f1(g_out, p_out, labels)

    # 8. Bootstrap: one rng, slice draw first, then rest, each side keeps its size.
    rng = np.random.default_rng(seed)
    gaps = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        i = rng.integers(0, n_slice, n_slice)
        o = rng.integers(0, n_rest, n_rest)
        gaps[b] = side_f1(g_in[i], p_in[i], labels) - side_f1(g_out[o], p_out[o], labels)
    low, high = np.percentile(gaps, [2.5, 97.5])

    # 9. Plain floats, 4 decimals.
    return (round(float(gap), 4), round(float(low), 4), round(float(high), 4))
