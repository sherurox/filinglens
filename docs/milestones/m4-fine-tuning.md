# M4: Fine-tuning a small model

Teach a 1.7B model from an 8B one, on a laptop GPU with 8 GB of memory.

## What

- An 8B teacher (Qwen3-8B) labeled <!--n:teacher_pool-->7,200<!--/n--> paragraphs on Kaggle's free GPUs.
- A filter fixed in advance kept <!--n:teacher_kept-->6,259<!--/n--> of those labels.
- A 1.7B student (Qwen3-1.7B) was trained on part or all of them with QLoRA: the base model stays frozen at 4 bits, and only a small adapter is trained (<!--n:model_params_trained-->17,432,576<!--/n--> of <!--n:model_params_all-->1,738,007,552<!--/n--> parameters, about one in a hundred).
- Ablations on the development set, a small hyperparameter search, and one run on the test set.

## Why

The task runs over every risk paragraph of 300 companies, so the model has to be small enough to run at home. The teacher doesn't fit in 8 GB, but it only has to run once. [Decision 0006](../adr/0006-distilled-student.md) lists the options.

## Results

Category macro-F1 on the test set, scored once:

| Model | Score | Answers that follow every rule |
|---|---|---|
| Base model with a prompt | <!--n:base_test_f1-->0.6525<!--/n--> | <!--n:base_rule_valid-->64<!--/n--> of <!--n:m2_test_rows-->65<!--/n--> |
| Teacher, 8B | <!--n:teacher_test_f1-->0.783<!--/n--> | <!--n:teacher_rule_valid-->64<!--/n--> of <!--n:m2_test_rows-->65<!--/n--> |
| **Student, 1.7B** | **<!--n:student_test_f1-->0.7948<!--/n-->** | <!--n:student_rule_valid-->65<!--/n--> of <!--n:m2_test_rows-->65<!--/n--> |

- **Better than the base model:** by <!--n:student_vs_base_diff-->0.1423<!--/n--> (95% interval <!--n:student_vs_base_low-->0.0276<!--/n--> to <!--n:student_vs_base_high-->0.2621<!--/n-->).
- **A tie with the teacher:** the difference is <!--n:student_vs_teacher_diff-->0.0118<!--/n-->, and its interval runs from <!--n:student_vs_teacher_low-->-0.0513<!--/n--> to <!--n:student_vs_teacher_high-->0.0876<!--/n-->.

**More data was worse.** On the development set:

| Trained on | Category macro-F1 |
|---|---|
| Nothing (base model) | <!--n:dev_base_f1-->0.6437<!--/n--> |
| **1,500 teacher labels** | **<!--n:dev_student_f1-->0.7414<!--/n-->** |
| All <!--n:teacher_kept-->6,259<!--/n--> teacher labels | <!--n:dev_all_rows_f1-->0.6411<!--/n--> |

With more teacher labels the student copies the teacher more closely, including the cases where the teacher and the silver labels disagree. The version trained on 1,500 labels ships. It took <!--n:sft_steps-->188<!--/n--> steps, with at most <!--n:sft_peak_mib-->4,180<!--/n--> MiB of GPU memory reserved.

**The same input gave different answers.** Early runs of the base model disagreed with each other, although nothing was random: requests were batched differently, and rounding changed. Every comparison here answers one request at a time, which gave identical output in a repeated run.

## Limits

- The labels are silver ([M2](m2-labels-and-extraction.md)), so a tie with the teacher means equal agreement with a third model, not equal correctness.
- The test set has <!--n:m2_test_rows-->65<!--/n--> paragraphs. Only large differences show up.
- One random seed per setting. The search ended at the edge of its range, so a better learning rate may exist.
- The student was never shown text that isn't a risk, and can't say so when it sees some.
- The shipped version had the best development score of several. That makes the development score flattering; the test score is the one to use.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup).

Three environments: `uv run` (main), `~/venvs/fl-train` (training: PyTorch, PEFT, bitsandbytes, Liger, MLflow, Optuna; versions in `bench/train_env.txt`), `~/venvs/fl-gpu` (vLLM). MLflow runs in Docker. The teacher step needs a Kaggle account (phone-verified for GPU) and its API token in `~/.kaggle/access_token`.

```bash
TRAIN=~/venvs/fl-train/bin/python; GPU=~/venvs/fl-gpu/bin/python
EVAL="--gpu-memory-utilization 0.84 --max-model-len 4608 --max-num-seqs 1"
docker compose up -d --wait mlflow                                # http://127.0.0.1:55000
uv run python -m filinglens.train.teacher_inputs                  # balanced pool, leakage 0/0/0
# Kaggle: upload the inputs as a private dataset, run notebooks/kaggle_teacher_driver.py on 2x T4,
# download the notebook output to data/interim/teacher/kaggle_out/ (also saved as the private
# Kaggle dataset filinglens-teacher-labels)
uv run python -m filinglens.train.filter_teacher
uv run python -m filinglens.train.sft_data --teacher data/interim/teacher/filtered.jsonl
bash scripts/fl_m4_ablate.sh "AC power"                           # dev ablations
$TRAIN -m filinglens.train.optuna_search --arm teacher --baseline-rank 16 --baseline-lr 2e-4
bash scripts/fl_m4_final.sh "AC power"                            # dev check + all-rows retrain (a finding, not shipped)
# shipped student (already trained by the ablations): teacher arm, 1,500 rows, r16, lr 2e-4, 1 epoch
$TRAIN -m filinglens.train.sft --arm teacher --teacher-limit 1500 --epochs 1 --rank 16 --lr 2e-4
# test, once: base and student predictions, then comparison + registry
$GPU -m filinglens.extract.fields generate --variant zero --split test --allow-test $EVAL --tag base-det
$GPU -m filinglens.extract.fields generate --variant zero --split test --allow-test $EVAL --max-lora-rank 16 \
  --lora data/interim/adapters/teacher-n1500-r16-lr0.0002-e1/adapter
uv run python -m filinglens.train.final_comparison --allow-test
```
