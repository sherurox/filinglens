# 0003: Label with open models, and call the labels silver

**Status:** accepted, with a human check added in December. **Decided:** 19 November 2026.

## Context

Training and evaluating the extraction model needs labeled risk paragraphs. The specification asked for hand labels. One person was available, and the terms of a hosted model may not allow training on its answers.

## Options

| Option | For | Against | Basis |
|---|---|---|---|
| Hand labels for the whole set | The real target | Slow for one person; the author chose automatic labels for this milestone | on paper |
| Labels from a hosted model | No GPU time | Training on its output depends on the provider's terms | on paper |
| **Labels from a local open model, with a second one to compare** | Repeatable; the license allows it | Scores measure agreement with a model, not correctness | measured |

## Decision

One open model labels the paragraphs from a written guide, and a second model labels them again to measure agreement. The labels are called **silver** everywhere. A later check by a human on a 10% sample tests how far they can be trusted.

## Consequences

- Every extraction score in this project means "agrees with the silver labels". The documents say so next to the scores.
- The human check agreed with the silver **categories** at a kappa of <!--n:kappa_hand_silver_category-->0.7173<!--/n-->, so categories are used in the product.
- It agreed with the silver **severity** at only <!--n:kappa_hand_silver_severity-->0.1422<!--/n-->, so severity isn't in the explorer's data.
- The human check is one volunteer and 33 paragraphs. It shows a tendency and proves little.

**Evidence:** `bench/kappa.json`, `bench/relabel_agreement.json`, `docs/LABELING_GUIDE.md`, `gold/`.
