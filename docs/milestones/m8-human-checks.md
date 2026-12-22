# M8: Human checks and loose ends

Do what earlier milestones had left open: labels by a person, a check by hand, one more training method, and a recorded demo.

## What

- A volunteer labeled <!--n:relabel_rows-->33<!--/n--> paragraphs twice, without seeing the model's labels.
- The 100 company matches from [M2](m2-labels-and-extraction.md) were checked by hand.
- DPO, a second training step that learns from pairs of good and bad answers.
- A [recorded demo](../DEMO.md) of the API on Cloud Run.

## Why

Up to here, every risk label came from a model. Without a person in the loop, nobody could say what the scores mean. DPO was optional in the plan; it was tried because "it didn't help" is also a result, if the test is fair.

## Results

**The volunteer and the silver labels** (Cohen's kappa; 1 is full agreement, 0 is chance):

| Comparison | Category | Severity |
|---|---|---|
| The volunteer's two passes | <!--n:kappa_hand_twice_category-->0.8565<!--/n--> | <!--n:kappa_hand_twice_severity-->0.7492<!--/n--> |
| The volunteer and the silver labels | <!--n:kappa_hand_silver_category-->0.7173<!--/n--> | **<!--n:kappa_hand_silver_severity-->0.1422<!--/n-->** |

Category labels hold up reasonably well. Severity labels don't, although the volunteer is consistent about severity. That is why the website doesn't show severity.

**Company matches.** <!--n:entity_company_correct-->100<!--/n--> of 100 are the same company. The automatic check had counted <!--n:entity_cik_correct-->97<!--/n-->; the other three had moved to a new SEC registration after a merger.

**DPO didn't help.** Category macro-F1, with <!--n:dpo_pairs-->200<!--/n--> training pairs:

| | Before DPO | After DPO | Difference (95% interval) |
|---|---|---|---|
| Development set | <!--n:dpo_dev_before-->0.7414<!--/n--> | <!--n:dpo_dev_after-->0.6239<!--/n--> | <!--n:dpo_dev_diff-->-0.1175<!--/n--> (<!--n:dpo_dev_low-->-0.2004<!--/n--> to <!--n:dpo_dev_high-->-0.0243<!--/n-->) |
| Test set | <!--n:dpo_test_before-->0.7948<!--/n--> | <!--n:dpo_test_after-->0.7128<!--/n--> | <!--n:dpo_test_diff-->-0.082<!--/n--> (<!--n:dpo_test_low-->-0.1961<!--/n--> to <!--n:dpo_test_high-->0.0209<!--/n-->) |

On the test set the interval includes zero, so by the committed rule no difference was detected, and the M4 model stays. On the development set the drop is clear. One category was the wrong answer in a large part of the pairs, and the model learned to avoid that category instead of telling categories apart.

## Limits

- One volunteer and <!--n:relabel_rows-->33<!--/n--> paragraphs. The volunteer was often unsure, and remembered three paragraphs in the second pass.
- The author checked the company matches with both SEC numbers visible, which makes agreement easier.
- One DPO setting was tried and not tuned. Balanced pairs might do better.
- The Cloud Run demo has a known fault: after a few idle minutes the database closes the connection and the API returns errors until it restarts. M9 fixed this in the API that the site uses.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup). The cloud steps use free plans only; how to remove each resource is in the [teardown table](../../README.md#resources-and-teardown-0).

The FL-M5 cloud setup for the video, the FL-M4 environments (`~/venvs/fl-train`, `~/venvs/fl-gpu`) and MLflow for DPO. Each rule is committed before the step it governs; the test split runs once.

```bash
set -a; source .env; set +a
# C1: $0 check (three values read by hand in the console), then the recorded walk-through
TRIAL_CREDIT_LEFT=<USD> TRIAL_DAYS_LEFT=<n> NET_COST=<USD> bash scripts/fl_m8_freecheck.sh | tee bench/m8_cloudrun_freecheck.txt
bash scripts/fl_m8_demo.sh --no-answer   # rehearsal, 0 Gemini calls; then leave the service idle >= 15 min
bash scripts/fl_m8_demo.sh               # 1 Gemini call; refuses after 3 in total
# human re-label (pass 2 refuses to start < 7 days after pass 1) and entity hand-check
uv run python -m filinglens.extract.hand_label sample
uv run python -m filinglens.extract.hand_label label --pass 1
uv run python -m filinglens.extract.hand_label label --pass 2   # 7 days later, same labeler
uv run python -m filinglens.eval.relabel_report                 # bench/relabel_agreement.json
uv run python -m filinglens.extract.entity_hand check --checker author
uv run python -m filinglens.extract.entity_hand score
# DPO: pairs, dry run, training (MLflow up: docker compose up -d --wait mlflow)
uv run python -m filinglens.train.dpo_data candidates
~/venvs/fl-gpu/bin/python -m filinglens.train.dpo_data generate --gpu-memory-utilization 0.70
uv run python -m filinglens.train.dpo_data build
~/venvs/fl-train/bin/python -m filinglens.train.dpo --dry-run
~/venvs/fl-train/bin/python -m filinglens.train.dpo --note "AC power, Best performance"
# dev, then (after bench/m8_dpo_rule.json) test once; the student is re-scored in the same environment
E="--variant zero --max-model-len 4608 --max-num-seqs 1 --max-lora-rank 16 --gpu-memory-utilization 0.70"
for s in dev test; do
  T=$([ $s = test ] && echo --allow-test)
  ~/venvs/fl-gpu/bin/python -m filinglens.extract.fields generate --split $s $T $E --lora data/interim/adapters/dpo-b0.1-lr5e-05-e2/adapter
  ~/venvs/fl-gpu/bin/python -m filinglens.extract.fields generate --split $s $T $E --lora data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter --tag student-m8
  for t in dpo-b0.1-lr5e-05-e2 student-m8; do uv run python -m filinglens.extract.fields score --variant zero --split $s $T --tag $t; done
  uv run python -m filinglens.train.compare --a student-m8 --b dpo-b0.1-lr5e-05-e2 --split $s $T
done
```
