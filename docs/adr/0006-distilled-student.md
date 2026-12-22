# 0006: Distill a small student, and ship the one trained on fewer rows

**Status:** accepted. **Decided:** 24 November 2026.

## Context

Labeling every paragraph needs a model that runs on an 8 GB laptop GPU. The 8B teacher is accurate but doesn't fit there, so it ran on Kaggle's free GPUs. The 1.7B model fits, but with a prompt alone it is weaker.

## Options

Agreement with the silver categories (macro F1):

| Option | Development, 71 rows | Test, 65 rows | Basis |
|---|---|---|---|
| 1.7B model with a prompt, not trained | 0.6437 | <!--n:base_test_f1-->0.6525<!--/n--> | measured |
| Student trained on 191 silver rows | 0.6404 | not run | measured |
| **Student trained on 1,500 teacher rows** | 0.7414 | <!--n:student_test_f1-->0.7948<!--/n--> | measured |
| Student trained on all 6,259 teacher rows | 0.6411 | not run | measured |
| The teacher itself | 0.663 | <!--n:teacher_test_f1-->0.783<!--/n--> | measured |

## Decision

Train with QLoRA on teacher labels that pass a filter fixed in advance, and ship the adapter with the best development score, trained on 1,500 rows.

## Consequences

- On the test the student beats the same model with a prompt alone, and its difference from the teacher is within the noise.
- **More data made it worse here.** With all rows the student copied the teacher more closely, including its disagreements with the silver labels.
- Development data chose among several adapters, which flatters that score. The single test run shows its real level.
- The student almost never answers "not a risk", because every training row was one. Introductions therefore get a risk category on the site.

**Evidence:** `bench/m4_test_comparison.json`, `bench/teacher_filter.json`, `docs/EXPERIMENTS.md`, `src/filinglens/train/sft.py`.
