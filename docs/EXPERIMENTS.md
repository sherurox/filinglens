# Experiments

Every number here comes from a committed file in `bench/` (named next to it) and the command recorded inside that file. Test splits are run once per final setting; settings are chosen on dev.

## FL-M2: labels, tables and extraction

### Deviation from the spec: silver labels (decided 19 Nov 2026)

The spec asks for a hand-labeled gold set and a human test-retest kappa. This milestone uses **silver labels** instead: the 330 sampled risk-factor paragraphs were labeled by a local open-weight model following the committed guide (`docs/LABELING_GUIDE.md` v1.0, condensed in `docs/labeling/silver_prompt.md`). Consequences:

- `gold/risk_paragraphs.*.jsonl` is a silver set, not a gold set.
- The agreement number below is between two models, not a human's reliability.
- Extraction F1 against these labels measures agreement with the silver labeler, not correctness.
- The table ground truth is not affected: it comes from the HTML each page image is rendered from.

**FL-M8 update:** a human re-label of 10% of the set now exists (rule committed first; one volunteer, pass 1 on 5 Dec and pass 2 on 14 Dec 2026): category kappa 0.8565 between the two passes and 0.7173 between the hand labels and the silver labels; severity kappa against silver only 0.1422. Details in the FL-M8 section. The silver labels themselves are unchanged.

### Silver labels and labeler agreement

Labelers: `ibm-granite/granite-4.1-3b` (FP8, primary) and `Qwen/Qwen3-4B-AWQ` (check), greedy decoding constrained to a JSON schema (`bench/silver_ibm-granite-granite-4-1-3b.json`, `bench/silver_qwen-qwen3-4b-awq.json`).

| | Granite 4.1 3B | Qwen3-4B-AWQ |
|---|---|---|
| Answers following the rules | 327 / 330 | 328 / 330 |
| Severity 2 share (of valid answers) | 268 / 327 | 285 / 328 |
| Time for 330 paragraphs, incl. model load | 91.1 s | 310.1 s (incl. download) |
| Peak GPU memory (display included) | 7,695 MiB | 7,759 MiB |

Silver set (`gold/MANIFEST.json`): 327 paragraphs kept (3 dropped: the primary answer broke the rules), split by company into 191 train / 71 dev / 65 test.

Agreement between the two labelers on the 326 paragraphs both answered validly (`bench/kappa.json`, 2,000 bootstrap resamples):

| Field | Observed agreement | Cohen's kappa | 95% CI |
|---|---|---|---|
| Category (11 classes) | 0.733 | 0.697 | 0.644–0.747 |
| Severity (1–3) | 0.813 | 0.303 | 0.168–0.422 |
| Severity, quadratic weights | 0.813 | 0.343 | 0.216–0.454 |
| First-seen year, quadratic weights | 0.785 | 0.781 | 0.695–0.852 |

Reading: category agreement is substantial; severity has high raw agreement but low kappa because both models answer "2" for most paragraphs (chance agreement is already high), so severity labels carry little information. The most frequent category disagreements are competition_demand vs people (10) and competition_demand vs operations_supply (9).

### Table extraction: cell accuracy on rendered 10-K tables

Pages: 50 real tables from 10-K HTML, rendered by Chromium at letter width (2x), one company per page, 10 dev / 40 test (`bench/table_pages.json`). Ground truth: each table's logical rows (label + numbers in reading order) from the same HTML. Metric (`src/filinglens/extract/table_metrics.py`): a true cell is (row, k-th number); rows are matched by label; cell accuracy = correct true cells / all true cells (micro), with precision = correct / predicted cells.

| Method | Dev accuracy | **Test accuracy (micro)** | Test macro | Test precision | Rows matched (test) | Source |
|---|---|---|---|---|---|---|
| Tesseract 5.5.0, psm 4 (chosen on dev over psm 6: 0.8224, psm 11: 0.8454) | 0.8684 | **0.7254** | 0.7534 | 0.8266 | 0.908 | `bench/tables_ocr_*_psm*.json` |
| Qwen3-VL-2B-Instruct (FP8), image only, prompt v2 | 0.6053 | **0.5351** | 0.5819 | 0.4938 | 0.618 | `bench/tables_vlm_image_*_p2.json` |
| Qwen3-VL-2B-Instruct (FP8), image + OCR rows as hint, prompt v2 | 0.4474 | **0.4619** | 0.4584 | 0.4040 | 0.562 | `bench/tables_vlm_image_ocr_*_p2.json` |

Test: 40 pages, 1,708 true cells. The VLM returned valid JSON for 38 of 40 test pages in both variants; 287.2 s (image) and 399.4 s (image+OCR) for 40 pages including model load; peak GPU memory 7,889 MiB.

Findings:
- On clean, rendered pages, plain OCR with a position-based row/cell grouping beats a 2B vision-language model by about 19 points of cell accuracy, and is far faster (CPU only; seconds per page are in the bench files).
- The VLM reads digits well; its errors are structural: emitting each cell as its own row, or adding the title and year headers as rows. Prompt v2 (what a row is, plus a worked example) addressed most of this on dev.
- Giving the VLM the OCR rows as a hint made it worse: it tends to copy OCR's mistakes and row breaks.
- Dev was a poor predictor of test for OCR (0.8684 vs 0.7254): 10 dev pages are too few. Settings were still chosen on dev only.

History (kept for honesty, not comparable with the table above):
- The first page draw (before a ground-truth fix for "—%" nil cells, which changed which tables qualified) gave OCR psm 4 dev 0.9457 / test 0.6884, and VLM prompt v1 dev 0.2287 (image) / 0.5116 (image+OCR) (`bench/tables_vlm_*_dev_p1_run.json` holds the v1 run logs).
- The ground-truth fix redrew the 50 pages; all numbers in the table above are on the current draw.

Limits: pages are rendered from HTML, so they are cleaner than scanned annual reports; one table per page; 2B model in FP8 (the vision encoder may be quantized too); single run per setting.

### Prompted extraction baseline (the bar M4 must beat)

Model: `Qwen/Qwen3-1.7B` (Apache-2.0, BF16), the base of M4's student. It gets the silver labeler's rules (`docs/labeling/silver_prompt.md`), each paragraph with its heading and earlier-year candidates, and the same JSON schema (`src/filinglens/extract/fields.py`). Answers that break the rules, and `not_a_risk` answers, count as wrong. Labels are silver, so every score is **agreement with the silver labeler (Granite 4.1 3B)**, not correctness.

Variant choice on dev (71 paragraphs), rule fixed in advance: the higher category macro-F1 runs on test once (`bench/fields_{zero,fewshot}_dev.json`).

| Variant (dev) | Category macro-F1 (95% CI) | Category accuracy | Severity macro-F1 | First-seen exact / within 1 year |
|---|---|---|---|---|
| **zero-shot (chosen)** | **0.5792** (0.401–0.679) | 0.6761 | 0.3618 | 0.4366 / 0.5493 |
| few-shot (one train example per category) | 0.5075 (0.340–0.600) | 0.5493 | 0.4285 | 0.6338 / 0.7746 |

**Test** (65 paragraphs, zero-shot, run once; `bench/fields_zero_test.json`):

| Rows | Rule-valid | **Category macro-F1** (95% CI) | Category accuracy | Severity macro-F1 | First-seen exact / within 1 year |
|---|---|---|---|---|---|
| All test rows | 64 / 65 | **0.6295** (0.474–0.712) | 0.6615 | 0.2832 | 0.4308 / 0.5846 |
| Rows where both silver labelers agree on the category | 47 / 48 | 0.6001 (0.464–0.666) | 0.7292 | 0.2667 | 0.3542 / 0.5417 |

Runs (`bench/fields_*_run.json`): 45.7 s for the 65 test paragraphs including model load; peak GPU memory 7,799 MiB (display included).

Findings:
- The few-shot examples improved severity and first-seen year on dev but lowered category F1, so the pre-set rule chose zero-shot; M4 can revisit examples per field.
- Severity is weak for every model here (labeler kappa 0.303, baseline macro-F1 0.28): the labels themselves carry little signal. (FL-M8: a human's severity agrees with the silver severity at kappa 0.1422.)
- On the agreed subset, accuracy rises (0.729) while macro-F1 falls (0.600): with 48 rows and 11 classes, a few rare classes move macro-F1 a lot; the wide CIs say the same.
- These are the numbers M4's fine-tuned student must beat, on the same test split and the same silver labels.

### Entity resolution: company names to CIKs (D4)

Deviation from the spec: the spec asks for precision on 100 *hand-checked* pairs. Here the check is automatic, against SEC's own identifier. Each query is a (CIK, name) pair a filer used in FSDS `sub.txt` (2018q1–2026q3); the resolver sees only the name, matches it against current names in `company_tickers.json` (fetched 19 Nov 2026: 7,993 CIKs), and is right only if it returns the filer's own CIK. Filers that are not listed today stay in the queries: for them any match is a false merge.

Resolver (`src/filinglens/extract/entities.py`): normalized name (punctuation, state tags such as `/DE/` and legal forms removed) → compact key (spaces removed) → fuzzy IDF-weighted token Jaccard over candidates that share a rare token (in ≤ 200 reference names). A key shared by two CIKs returns no match.

Setting: companies split in half by `sha256('20261119:<cik>')`; threshold (0.50–0.95) and margin (0–0.2) chosen on the tune half by F0.5, then the eval half scored once (`bench/entity_eval.json`).

| Half | Queries | True company listed | Matched | Correct | Precision | Recall | F0.5 |
|---|---|---|---|---|---|---|---|
| Tune (chosen: threshold 0.95, margin 0.2) | 7,376 | 4,111 | 3,262 | 3,225 | 0.9887 | 0.7845 | 0.9397 |
| **Eval** | 7,524 | 4,240 | 3,390 | 3,343 | **0.9861** | 0.7884 | 0.939 |

**D4** (`bench/entity_precision.json`, pairs in `bench/entity_pairs_100.csv`): 100 matches drawn at random from the eval half: **97 / 100 correct, precision 0.97 (Wilson 95% CI 0.916–0.990)**. All 100 are exact-name matches. A second sample that leaves out exact-name matches has only 2 pairs (both correct), because the chosen setting makes almost no non-exact matches.

Eval matches by method: exact 3,341 / 3,388 correct (0.9861, CI 0.9816–0.9896); compact 1 / 1; fuzzy 1 / 1.

Findings:
- **The tune half limited fuzzy matching to near-identical names.** F0.5 picked the strictest corner of the grid (threshold 0.95, margin 0.2). Below a score of 0.9 the best candidate is usually the wrong company (tune half: 0.8–0.9: 8 of 21 right; 0.7–0.8: 26 of 75; 0.6–0.7: 27 of 94; 0.5–0.6: 33 of 189); at 0.9–1.0 it was right 4 of 4. The resolver is in effect exact-name-or-nothing on this task (1 fuzzy match on the eval half).
- **Misses are mostly renames, not blocking.** Of 880 tune-half listed companies whose name did not match exactly, only 237 share any token with the current name (II-VI → Coherent); 197 of those 237 are reachable through a rare token. The low pair completeness on the eval half (0.2328) is driven by renames.
- **Errors (47 on eval, all exact-name):** 44 are filers not listed today whose normalized name equals a listed company's. Most are the same company under a successor SEC registrant (new CIK after a holding-company formation, merger or redomicile: Walt Disney, Caesars, Spectrum Brands, Noble), which a check by CIK counts as wrong. The rest are true name collisions (Trinity Capital Corp vs Trinity Capital Inc., United Bancshares /PA vs /OH, Regency Centers LP vs Corp). So the precision above is strict for "same registrant" and a lower bound for "same economic company".
- **FL-M8 hand check of the same 100 pairs** (`bench/entity_hand_precision.json`): same registrant 97 / 100, agreeing with the CIK check on every pair; same company 100 / 100 (Wilson 0.963–1.0). The CIK check's 3 errors are successor registrants. Details in the FL-M8 section.
- Blocking compared 188,542 pairs instead of 33,003,097 (reduction ratio 0.9943) for the 4,129 eval queries without an exact match.

Master table: `gold/company_master.csv` (300 companies: CIK, current name, tickers, exchanges, SIC, sector, EIN, state of incorporation, fiscal year end, former names, FSDS names; 181 have former names, 48 have several tickers). Dedup report: `bench/entities.json` (ticker file: 1,433 of 7,993 CIKs have several tickers, 8 normalized names belong to several CIKs; FSDS: 14,900 (CIK, name) pairs from 12,078 filers, 2,207 filers used more than one normalized name).

## FL-M4: fine-tune and distill

Student `Qwen/Qwen3-1.7B` (Apache-2.0, the FL-M2 baseline's base), teacher `Qwen/Qwen3-8B-AWQ` (Apache-2.0) on Kaggle. Labels are still **silver** (Granite 4.1 3B), so every score below is agreement with the silver labeler, not correctness. Settings are chosen on dev (71 rows); test (65 rows) is scored once, in the final comparison.

### Deviations from the spec

- **"Gold only" arm → "silver only":** there is no gold data (FL-M2 decision). The silver arm is the 191 train rows. Test labels are also Granite's, so the silver arm is trained toward the labeler it is scored against.
- **Sequence length 4,096, not ≤ 2,048:** the system prompt alone is 1,098 tokens; examples have median 1,758, p95 2,321, max 4,039 tokens. At 2,048 a large share of examples would be dropped (the trainer drops over-long examples instead of cutting the answer). Liger's fused linear cross-entropy makes 4,096 fit in 8 GB (below).
- **transformers `Trainer` + PEFT, not TRL's `SFTTrainer`:** TRL truncates over-long examples from the end (that would cut the answer, the only part with loss) and its token-accuracy metric needs full logits, which the fused loss never builds. Completion-only masking is ~20 tested lines in `train/sft.py`.
- **Deterministic evaluation** (`--max-num-seqs 1`) for every FL-M4 comparison, base model included; see "Batch-dependent nondeterminism" below. FL-M2's numbers were batched.

### Teacher labels on Kaggle

Kaggle notebook, 2× T4, one vLLM 0.34.0 process per GPU (data parallel; no tensor parallelism: the model fits one T4 and the T4s have no NVLink), AWQ kernel in fp16 (Turing has no bf16 or Marlin), greedy decoding, thinking off, the silver labeler's prompt, schema and rules, top-20 logprobs at the category step (`bench/teacher_run/`, `bench/teacher_smoke.json`).

| | Rows | Rule-valid | Notes |
|---|---|---|---|
| Smoke (one T4) | 200 pool rows | 193 | 0.57 rows/s after a 143 s engine start; KV cache 38,912 tokens |
| Pool (training inputs) | 7,200 | 7,037 | 166 `not_a_risk` → 6,871 valid risks; first token consistent 7,189; 3,600 rows per GPU in 6,396.4 s and 6,697.6 s |
| Dev | 71 | 67 | 4 risks without `first_seen_year` |
| Test | 65 | 64 | scored only in the final comparison |

Wall time 7,098.4 s including installs. Pool inputs (`train/teacher_inputs.py`, `bench/teacher_inputs.json`): 7,200 rows = 240 per sector × year cell, written round-robin so every prefix is balanced; no text shared with a dev or test company and no silver-sample rows (leakage 0 / 0 / 0).

**Teacher vs silver on dev** (Kaggle run, batched decoding): category macro-F1 0.663 (0.46–0.737), accuracy 0.7042.

### Filtering the teacher labels (`bench/teacher_filter.json`)

Rule fixed before any filtered result was seen, applied in order: rule-valid → not `not_a_risk` → first token consistent → chosen-category confidence ≥ τ = 0.9 (fixed, not tuned on 71 dev rows) → keyword heuristic for the guide's precedence rules (pandemic, climate, tariffs/sanctions/war, cyber) doesn't disagree (it abstains when 0 or ≥ 2 patterns fire).

| Kept | rule_invalid | not_a_risk | inconsistent_first_token | low_confidence | heuristic_disagrees |
|---|---|---|---|---|---|
| **6,259 / 7,200** | 163 | 166 | 11 | 515 | 86 |

Confidence of the 6,871 valid risks: < 0.5: 26; 0.5–0.9: 499; 0.9–0.99: 444; 0.99–0.999: 483; 0.999–0.9999: 425; ≥ 0.9999: 4,994. So 525 are below 0.9 (515 of them reach the confidence step; the rule is applied in order), but most labels sit near 1: greedy decoding with a long rule prompt makes the teacher very peaked, which is not calibration.

On dev, agreement with silver among rows kept by τ: 0.746 (τ 0) → 0.790 (τ 0.9, 62 rows) → 0.793 (τ 0.99, 58 rows). The heuristic fired on 11 dev rows and agreed with silver on 9.

SFT arms (`bench/sft_data.json`, data version `c22a1742…`): silver 191, teacher 6,259, both 6,450.

### Training setup and memory (D2)

QLoRA on Qwen3-1.7B: NF4 with double quantization, bf16 compute, LoRA on all linear projections (alpha = 2 × rank, dropout 0.05), batch 1 × gradient accumulation 8, cosine schedule with 5% warm-up, AdamW, gradient checkpointing, max length 4,096, seed 0. VRAM capped at free-at-start − 300 MiB (`torch.cuda.set_per_process_memory_fraction`), because on WSL the driver's sysmem fallback otherwise spills into system RAM silently (the NVIDIA "Prefer No Sysmem Fallback" setting did not stop it).

| Measurement | Result | Source |
|---|---|---|
| Smoke, batch 1 × 1,024 random tokens | 4,691 MiB allocated / 5,216 MiB reserved, 945 tok/s | `bench/train_smoke.json` |
| Smoke, 2,048 tokens, no cap | spilled to system RAM (484 tok/s); kept as `_spill`, not a VRAM figure | `bench/train_smoke_*` |
| Smoke, 2,048 tokens, capped, no Liger | OutOfMemoryError (1.16 GiB under a 6,699 MiB cap): the cap works | `bench/train_smoke_*` |
| Liger fused linear CE, 2,048 / 4,096 tokens | 3,090 / 3,434 MiB at 752 tok/s; 4,065 / 4,330 MiB at 675 tok/s; loss equal to the non-Liger run to 3 decimals | `bench/train_smoke_*liger*.json` |
| Silver arm, 30 steps | loss 2.565 → 0.4775; peak 3,995 / 4,204 MiB; 18.14 s per step | `bench/sft_silver-r16-lr0.0002-s30.json` |
| Silver arm, 2 epochs | 48 steps, mean loss 0.7057, 986 s; peak 3,995 / 4,204 MiB; max 63.6 °C | `bench/sft_silver-r16-lr0.0002-e2.json` |
| Teacher arm, 1,500 rows, 1 epoch | 188 steps, mean loss 0.3605, 3,757.8 s; peak 3,551 / 4,180 MiB; max 64.6 °C | `bench/sft_teacher-n1500-r16-lr0.0002-e1.json` |
| Final retrain, all 6,259 teacher rows, 1 epoch (not shipped, see below) | 783 steps, mean loss 0.2868, 13,245.0 s (16.92 s per step); peak 3,960 / 4,118 MiB; max 68.8 °C | `bench/sft_teacher-r16-lr0.0002-e1.json` |

Peak VRAM for every FL-M4 training run stayed under 4.2 GiB reserved on the 8 GB card with 4,096-token examples. Per-step loss, learning rate, gradient norm, GPU temperature and reserved VRAM are in MLflow (experiment `fl-m4-sft`; the shipped student is run `2b109c9f…`, the full-data run `246addd1…`) and, for runs from 23 Nov on, also in each run's `steps.jsonl`.

### Batch-dependent nondeterminism in evaluation

The base model on the same 71 dev prompts gave category macro-F1 0.5792 (FL-M2, 19 Nov) and 0.6255 (21 Nov), with only 33 of 71 raw outputs identical. Both runs were greedy. vLLM sizes its KV cache from the GPU memory free at start (224 vs 96 blocks in two runs), so requests are batched differently and bf16 rounding differs, which flips some greedy choices. With `--max-num-seqs 1` (one sequence at a time), two base runs gave **71 / 71 identical** outputs (about 158 s each). Every FL-M4 comparison uses `--gpu-memory-utilization 0.84 --max-model-len 4608 --max-num-seqs 1`. On dev, this variation (up to 0.05 macro-F1) is as large as the differences between training settings.

### Dev results (deterministic eval, 71 rows)

| Model | Category macro-F1 (95% CI) | Accuracy | Rule-valid | Severity macro-F1 | First-seen exact / ±1 year |
|---|---|---|---|---|---|
| Base (prompted) | 0.6437 (0.45–0.745) | 0.7324 | 69 / 71 | 0.368 | 0.493 / 0.6056 |
| Silver arm, r16, lr 2e-4, 2 epochs | 0.6404 (0.478–0.729) | 0.7465 | 71 / 71 | 0.3437 | 0.7465 / 0.8028 |
| **Teacher arm, 1,500 rows**, r16, lr 2e-4, 1 epoch | **0.7414** (0.523–0.821) | 0.7606 | 71 / 71 | 0.2969 | 0.7746 / 0.8592 |
| Both arms (191 silver + 1,500 teacher rows), r16, lr 2e-4 | 0.6951 (0.474–0.768) | 0.7042 | 71 / 71 | 0.2969 | 0.7324 / 0.8169 |
| Teacher arm, 1,500 rows, r8, lr 2e-4 | 0.725 (0.509–0.802) | 0.7465 | 71 / 71 | 0.2969 | 0.7324 / 0.8169 |
| Teacher arm, 1,500 rows, r16, lr 1e-4 | 0.7414 (0.523–0.821) | 0.7606 | 71 / 71 | 0.2969 | 0.7606 / 0.831 |
| Teacher arm, all 6,259 rows, r16, lr 2e-4 | 0.6411 (0.434–0.712) | 0.6901 | 71 / 71 | 0.294 | 0.7887 / 0.8732 |

Paired bootstrap (same 71 rows resampled for both models, 2,000 resamples; `bench/compare_dev_*.json`; "–" = in the bench file, not copied here):

| B vs A | Macro-F1 difference (95% CI) | Share of resamples where B is not better | Rows only A / only B gets right |
|---|---|---|---|
| Teacher-n1500 vs base | +0.0976 (−0.0439, 0.1945) | 0.111 | 5 / 7 |
| Silver-e2 vs base | −0.0034 (−0.1097, 0.1247) | 0.4485 | 5 / 6 |
| Teacher-n1500 vs silver-e2 | +0.101 (−0.0561, 0.1767) | 0.182 | 4 / 5 |
| Both-n1500 vs base | +0.0514 (−0.1079, 0.1616) | 0.3385 | – |
| Teacher-n1500 vs both-n1500 | +0.0463 (−0.0626, 0.1577) | 0.2155 | 2 / 6 |
| Teacher-n1500 r8 vs base | +0.0813 (−0.0615, 0.1818) | 0.159 | – |
| Teacher-n1500 lr 1e-4 vs lr 2e-4 | 0.0 | – | 0 / 0 |
| Teacher all rows vs base | −0.0027 (−0.1434, 0.1148) | 0.6115 | – |
| Teacher all rows vs teacher-n1500 | −0.1003 (CI in the bench file) | – | 8 / 3 |

**Choice rule (fixed before the ablation results):** a difference inside the CI is a tie, and the simpler or default setting wins. No setting differs significantly from another or from the base model on dev. Teacher vs both is a tie, so the teacher arm wins as the simpler one (one label source, and not trained on the labeler it is scored against). Rank 8, rank 16 and lr 1e-4 vs 2e-4 tie; the default (r16, lr 2e-4) is kept. lr 1e-4 matching lr 2e-4 to the last digit was checked: the adapters differ (different hashes and first-seen scores), and both get exactly the same rows' categories right.

### More teacher data lowered dev agreement

At r16 / lr 2e-4, dev macro-F1 by teacher rows: 0 (base) 0.6437 → 400 0.7002 → 1,500 0.7414 → 6,259 0.6411. Agreement with the *teacher's* dev answers rises at the same time: base 52 / 71 (0.732), 1,500 rows 61 / 71 (0.859), 6,259 rows 64 / 71 (0.901). The more the student imitates the teacher, the more it inherits the teacher's disagreements with the silver labels (the teacher agrees with silver on about 70% of dev rows). The first-seen year, where the teacher is strong, gets better with more data (0.7746 → 0.7887 exact).

**Decision (24 Nov, before test was scored):** the shipped student is **teacher-n1500-r16-lr0.0002-e1**, the adapter with the highest dev score. That is model selection on dev; picking the best of several on 71 rows flatters its dev score, and test shows its real level. Scoring both on test and keeping the better one was rejected (that would be choosing on test).

### Hyperparameter search (Optuna)

Objective (decided 23 Nov, before any trial): **held-out loss**, the mean completion-token loss on teacher rows 1,500–1,799 (300 rows), which no trial trains on. Dev macro-F1 was rejected as the objective: 71 rows can't rank settings a few points apart, and 8 trials chosen on dev would overfit it, leaving nothing to confirm with. Dev is used only to confirm.

Setup (`train/optuna_search.py`, study `fl-m4-teacher-n400`): teacher arm, first 400 teacher rows per trial, 1 epoch; learning rate log-uniform 5e-5 to 5e-4, rank {8, 16}; TPE (seed 0, 4 random start-up trials; Optuna's default of 10 would make 8 trials pure random search); the ablation winner enqueued as trial 0; one subprocess per trial; study stored in SQLite (resumable).

| Trial | Rank | Learning rate | Held-out loss | Wall s |
|---|---|---|---|---|
| 0 (baseline) | 16 | 2e-4 | 0.33982 | 985.6 |
| 1 | 8 | 1.77e-4 | 0.36024 | 972.2 |
| 2 | 16 | 1.75e-4 | 0.34564 | 970.9 |
| 3 | 16 | 1.37e-4 | 0.35163 | 971.8 |
| **4 (best)** | 16 | 4.86e-4 | **0.32874** | 971.8 |
| 5 | 16 | 5.32e-5 | 0.3837 | 972.6 |
| 6 | 16 | 4.88e-4 | 0.33149 | 972.9 |
| 7 | 8 | 4.82e-4 | 0.3329 | 973.3 |

8 of 8 trials completed (`bench/optuna.csv`, `bench/optuna.json`, MLflow run `ba05b3ef…` in `fl-m4-optuna`). Held-out loss falls as the learning rate rises, up to the edge of the range; rank barely matters near 4.8e-4. **Decision rule (fixed before the search):** the best trial replaces the ablation winner only if the lower end of the 95% CI of its dev macro-F1 difference against the baseline trial (both trained on 400 rows) is above 0. Result: trial 4 vs trial 0 on dev, 0.7111 vs 0.7002, +0.0109 (−0.0476, 0.0763), not better in 36% of resamples; accuracy +0.0141 (−0.0423, 0.0845); 2 / 3 rows → **tie, default kept** (`bench/compare_dev_optuna-teacher-n400-t00-…_vs_…-t04-….json`).

Limits: trials train 50 steps on 400 rows and a short run rewards a large learning rate; the final models train 188 or 783 steps. The best trial sits at the edge of the range, so the search didn't find an optimum (widening it: LATER). Two earlier starts of the study failed after their first trial (held-out loss built full logits in eval mode; a missing bench folder); both bugs are fixed and the failed studies are kept under `data/interim/`.

### Final comparison on test (D1)

Shipped student: **teacher-n1500-r16-lr0.0002-e1** (1,500 filtered teacher rows, r16, lr 2e-4, 1 epoch, 188 steps). Test: 65 rows, scored once (`train/final_comparison.py`; `bench/m4_test_comparison.json`; MLflow run `6ade9c36…` in `fl-m4-compare`; test metrics also logged into the student's training run). Base and student use the deterministic setting; the teacher's answers are its Kaggle test predictions (batched fp16 on a T4), re-parsed with the same rules as the others (0 validity flags changed).

| Model | Category macro-F1 (95% CI) | Accuracy | JSON-valid / rule-valid | Severity macro-F1 | First-seen exact / ±1 year |
|---|---|---|---|---|---|
| Base, prompted (FL-M2, **batched** decoding) | 0.6295 (0.474–0.712) | 0.6615 | – / 64 of 65 | 0.2832 | 0.4308 / 0.5846 |
| Base, prompted (deterministic) | 0.6525 (0.494–0.734) | 0.6769 | 65 / 64 of 65 | 0.2832 | 0.4 / 0.5538 |
| Teacher, Qwen3-8B-AWQ | 0.783 (0.624–0.866) | 0.7692 | 65 / 64 of 65 | 0.337 | 0.8 / 0.8615 |
| **Fine-tuned student, Qwen3-1.7B + LoRA** | **0.7948** (0.632–0.869) | **0.7846** | 65 / **65** of 65 | 0.2931 | 0.7846 / 0.8769 |

On rows where both silver labelers agree: base 0.6663, teacher 0.9192, student 0.9024 macro-F1.

Paired bootstrap on test (2,000 resamples):

| B vs A | Macro-F1 difference (95% CI) | B not better | Accuracy difference (95% CI) | Rows only A / only B right |
|---|---|---|---|---|
| Student vs base | **+0.1423 (0.0276, 0.2621)** | 0.0065 | +0.1077 (0.0, 0.2154) | 3 / 10 |
| Student vs teacher | +0.0118 (−0.0513, 0.0876) | 0.3625 | +0.0154 (−0.0462, 0.0923) | 2 / 3 |
| Teacher vs base | +0.1305 (0.0024, 0.2678) | 0.0245 | +0.0923 (−0.0154, 0.2) | 4 / 10 |

Reading: the 1.7B student beats its prompted base model on category macro-F1 (CI above 0) and **ties its 8B teacher**. It is the only model with every answer rule-valid. JSON-valid is 65 / 65 for all three because decoding is constrained to the JSON schema; rule-valid is the stricter check. The dev result "student above teacher" (0.7414 vs 0.663, the teacher measured batched) does not hold up on test as a win; it is a tie. Decoding alone moves the base model on test from 0.6295 (batched) to 0.6525 (deterministic).

### Model registry (D3)

Registered model **`filinglens-risk-student` version 1** in the MLflow registry: the LoRA adapter logged by training run `2b109c9f…` (`mlflow-artifacts:/1/2b109c9f…/artifacts/adapter`: adapter config and weights, tokenizer files, chat template). Version tags: base model `Qwen/Qwen3-1.7B` (Apache-2.0), training config, data version, git SHA, dev and test macro-F1, the test comparison run ID. The registered copy was downloaded and its weights' SHA-256 matched the local adapter. The adapter was trained on the NF4 base and is served on the bf16 base in vLLM (standard QLoRA practice; a small mismatch).

### Reliability: an MLflow outage must not kill training (23 Nov)

The first run of the ablation batch died at step 8 of 212: the MLflow container shut down (graceful stop at 03:23:31 UTC on 22 Nov; the cause outside the project is not confirmed), the metrics callback spent 8 min 14 s in HTTP retries and then raised, and the Trainer stopped. Fix (`f5aa353`): every step's metrics go to a local `steps.jsonl` first; the first failed MLflow call switches the run to offline mode, and the missed rows are replayed at the end; the bench JSON records `mlflow_synced`. The batch runner checks MLflow's `/health` before each step. Live test (12 steps, MLflow stopped for 26 s): offline at step 4, synced at the end, run FINISHED with loss at all 12 steps in MLflow, 18.02 s per step (17.75 s without an outage).

### Limits

- Silver labels everywhere: scores are agreement with Granite 4.1 3B, and the teacher agrees with silver on only about 70% of dev rows.
- 71 dev and 65 test rows: CIs of about ±0.12 macro-F1; most differences between settings are ties.
- One seed per setting.
- The student never sees `not_a_risk` (all eval rows are risks); it can't reject non-risk text.
- Teacher confidence is very peaked (4,994 of 6,871 valid risks at ≥ 0.9999), so the τ = 0.9 filter removes a tail (525 rows below 0.9), not a large share; it is not calibrated.
- DPO, optional here, was done in FL-M8: no detectable difference on test, so this student stays the shipped model (FL-M8 section).
- The teacher's dev and test predictions came from batched decoding on a T4; base and student were scored deterministically.
- The shipped student was chosen on dev from several adapters; one Optuna search, ending at the edge of its range.

## FL-M3: retrieval, ranking and offline A/B

Retrieval runs over the Item 1A risk-factor text of 2,198 10-Ks from 294 companies (fiscal 2018–2025): 201,516 paragraphs split into 203,200 chunks of at most 510 bge tokens (`bench/chunks.json`), embedded with `BAAI/bge-base-en-v1.5` (MIT, revision `a5beb1e3`). Queries are synthetic: one question per source paragraph, written by `Qwen/Qwen3-4B-AWQ` with the FL-M2 prompt (v2) and checks, and graded automatically. Grade 2 is the source paragraph's chunk holding the evidence quote; grade 1 is a chunk from the same company's other filings whose content words overlap it by at least 0.8 and that is at least half its size (the same risk, repeated in another year). No human judged relevance. Questions come only from FL-M2 train-split companies, split again by company hash into ret-dev (182 queries, 77 companies) and ret-test (1,137 queries, 75 companies: 175 from FL-M2's Q&A plus 962 added in T10a; `bench/ret_queries.json`).

*Correction (T12): the first version of this paragraph (`d94a40f`) said the corpus was the latest 10-K per company. Retrieval uses all 2,198 10-Ks; only the peer recommender uses the latest 10-K.*

### Why every search is filtered to one company (T4b)

Exact search over all 203,200 chunks put a relevant chunk in the top 10 for 0.2967 of ret-dev queries; restricted to the question's company, 0.6758; to its company and fiscal year, 0.8846 (`bench/retrieval_dev_diagnostics.json`). The questions name the company ("According to NDAQ's FY2019 10-K, …") while risk-factor text says "we", and boilerplate risks read almost the same at every company, so other companies' paragraphs crowd the top 10. The company is known at query time (the question checks require the ticker), so every store and both A/B arms filter by CIK. A year filter was not added: it needs the fiscal year parsed from the question, and grade-1 chunks from other years are relevant by definition (`docs/LATER.md`).

### Vector-store comparison (D1)

The same 203,200 vectors in four indexes, with the same HNSW settings where there is a graph (M 16, ef_construction 100, ef_search 100; inner product on normalized vectors): FAISS 1.16.0 `IndexFlatIP` (exact, the reference) and `IndexHNSWFlat` (company filter via `IDSelectorBatch`); pgvector 0.8.7 on PostgreSQL 18.7 (HNSW `vector_ip_ops`, B-tree on `cik`, `hnsw.iterative_scan = strict_order`); Qdrant 1.20.2 over gRPC (payload index on `cik`, `full_scan_threshold` 10,000 KB).

Build (`bench/index_build.json`, 24 CPUs, AC power):

| Store | Build | Size on disk / in the database |
|---|---|---|
| FAISS Flat | 0.2 s | 624,230,445 bytes |
| FAISS HNSW | 11.1 s (24 threads) | 653,550,778 bytes |
| pgvector | `COPY` 3.5 s, then HNSW 20.5 s (`maintenance_work_mem` 1 GB, 4 workers) | HNSW index 593,674,240 bytes; table + indexes 1,470,136,320 bytes |
| Qdrant | upload 12.3 s, indexed and green at 13.3 s | 202,752 of 203,200 vectors in HNSW segments (8 segments; the rest searched exactly) |

Search (`bench/vector_stores.csv`; 100 ret-dev queries, 500 timed searches per row after 2 warm-up passes, one query at a time, one search thread). "Filtered" is the production query (top 10 within the question's company); "unfiltered" searches all 203,200 vectors and is scored only against exact search. Tie-aware overlap counts a result as correct if its exact score is at least the exact 10th score − 1e-5 (as in ann-benchmarks), because repeated boilerplate gives tied scores.

| Store | Mode | Recall@10 | MRR@10 | NDCG@10 | Overlap with exact | Tie-aware overlap | Searches with < 10 results | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| FAISS Flat | filtered | 0.66 | 0.5023 | 0.4104 | 1.0 | 1.0 | 0 | 0.356 | 0.488 | 0.649 |
| FAISS HNSW | filtered | 0.54 | 0.441 | 0.33 | 0.54 | 0.55 | 47 | 0.237 | 0.369 | 0.415 |
| pgvector | filtered | 0.66 | 0.5023 | 0.4116 | 0.982 | 1.0 | 0 | 1.797 | 3.44 | 6.351 |
| Qdrant | filtered | 0.66 | 0.5023 | 0.4102 | 0.972 | 1.0 | 0 | 0.896 | 1.154 | 1.373 |
| FAISS Flat | unfiltered | | | | 1.0 | 1.0 | 0 | 20.42 | 24.091 | 25.781 |
| FAISS HNSW | unfiltered | | | | 0.851 | 0.875 | 0 | 0.231 | 0.352 | 0.391 |
| pgvector | unfiltered | | | | 0.88 | 0.903 | 0 | 1.497 | 2.202 | 2.409 |
| Qdrant | unfiltered | | | | 0.956 | 0.98 | 0 | 1.827 | 2.47 | 2.919 |

Reading:
- **Filtered, pgvector and Qdrant search exactly.** pgvector's planner used the `cik` B-tree (bitmap scan) and sorted that company's rows for all 100 queries (`bench/vector_stores.json`), and a company's ~700 points are below Qdrant's full-scan threshold. Their ID overlap below 1.0 is tie order: the tie-aware overlap is 1.0, and recall and MRR equal FAISS Flat's.
- **FAISS HNSW with a filter starves.** The selector hides other companies' points but the graph walk is unchanged, so with ~0.3% of points allowed, 47 of 100 searches ended with fewer than 10 results (recall 0.54 vs 0.66). Unfiltered, the same index is fine (tie-aware 0.875).
- **Unfiltered, the HNSW indexes trade overlap for speed** at the same M / ef: FAISS 0.875, pgvector 0.903, Qdrant 0.98 tie-aware overlap, all at 0.23–1.9 ms p50 against 20.42 ms for exact FAISS.
- Latencies are client-observed: FAISS runs in process, while pgvector and Qdrant include their client library, serialization and a localhost round trip, so part of their gap is transport.
- The A/B uses FAISS Flat, filtered: exact, and the fastest exact option here (p95 0.488 ms). The serving store is chosen in M6; for this filtered workload, every exact option costs under 4 ms at p95, against about 250 ms for the reranker.

### Reranker on ret-dev (D1)

`BAAI/bge-reranker-base` (MIT, revision `2cfc18c9`; XLM-RoBERTa cross-encoder, one logit) rescoring the filtered dense top 50, keeping the top 10 (`bench/reranker.csv`, `bench/reranker_dev.json`; 182 ret-dev queries; fp16 on the RTX 5070 Laptop GPU, one query's 50 pairs per batch):

| Variant | Recall@10 | MRR@10 | NDCG@10 | Rerank p50 ms | p95 ms | p99 ms | Recall@50 |
|---|---|---|---|---|---|---|---|
| Dense (FAISS Flat, CIK filter) | 0.6758 | 0.5264 | 0.4368 | | | | 0.8626 |
| Dense top-50 + bge-reranker-base | 0.7308 | 0.5708 | 0.488 | 240.37 | 279.26 | 291.26 | 0.8626 |

The dense recall reproduces T4b's 0.6758 exactly. 152 of 9,100 pairs were longer than 512 tokens; the chunk is cut, never the question. fp16 and fp32 logits differ by at most 0.01154 on the checked pairs; peak VRAM allocated 965 MiB. The decision on test is the A/B below.

### Offline A/B: does the reranker ship? (D2)

**Arms.** A: dense top-10 (FAISS Flat, exact inner product, CIK filter). B: dense top-50, rescored by `BAAI/bge-reranker-base` (MIT, revision `2cfc18c9`), keep the top 10.

**Pre-registration.** The decision rule was written by `ab pilot` from ret-dev only and committed in `15b4381` (`bench/ab_rule.json`, fixed 2026-11-24 23:00:19 UTC) before any ret-test query was embedded. `ab test` refuses to run unless that file is committed and unchanged. The rule: use every ret-test query; ship the reranker if and only if the 95% company-cluster bootstrap CI of the per-query NDCG@10 difference (B − A) lies above 0 **and** the reranker's p95 latency on ret-test is at most 500 ms; otherwise keep dense-only.

**Power analysis** (`bench/ab_power.json`, ret-dev pilot, 182 queries). The per-query NDCG@10 difference has sd 0.2752. Detecting a 0.03 gain at two-sided α 0.05 with 80% power needs 663 independent queries (paired t-test, noncentral t). Queries are not independent: questions about the same company move together. Two estimates of the company ICC disagree: 0.1434 (one-way ANOVA) and 0.0297 (implied by the ratio of the cluster to the query bootstrap CI widths). With a design effect of 1 + (m − 1)·ICC, the required n has no solution once ICC ≥ companies / n_independent = 75 / 663; at 0.1434 it has none, so adding questions per company cannot reach 80% power on 75 companies. Instead ret-test was grown from 175 to 1,137 queries (about 15 per company, T10a) and the rule uses all of them. Expected power at that size: 0.5602 at the ANOVA ICC, 0.8694 at the implied ICC (normal approximation); a simulation of the full rule at 75 × 16 gave 0.586 at the ANOVA ICC.

**Result on ret-test** (`bench/ab_test.json`, 1,137 queries, 75 companies, 10,000 company-cluster resamples, seed 0):

| Metric @10 | Dense (A) | Reranked (B) | Mean difference | 95% CI (company cluster) | Effect size d_z | Better / worse / tied |
|---|---|---|---|---|---|---|
| **NDCG (primary)** | 0.4238 | 0.5125 | +0.0888 | 0.0669 – 0.1099 | 0.2854 | 553 / 289 / 295 |
| Recall | 0.6904 | 0.7872 | +0.0967 | 0.0728 – 0.1207 | 0.2491 | 146 / 36 / 955 |
| MRR | 0.4792 | 0.5919 | +0.1128 | 0.0833 – 0.1407 | 0.2639 | 379 / 173 / 585 |

For reference, the query-level bootstrap gives an NDCG@10 CI of 0.0703 – 0.1065; the cluster CI is wider, as it should be. Recall@50 of the dense candidates, the ceiling the reranker can reach, is 0.8725.

Reranker latency on ret-test (`bench/reranker_test.json`; reranking step only, 50 pairs per query, fp16 on the RTX 5070 Laptop GPU, one query at a time, 1,137 samples): p50 229.39 ms, **p95 246.63 ms**, p99 276.21 ms. Peak VRAM allocated 963 MiB.

**Decision: ship the reranker.** Both conditions hold: the CI's lower bound (0.0669) is above 0, and p95 (246.63 ms) is under the 500 ms budget. Why this is a sound call and not a lucky one:

- The CI was computed at the company level, the unit the queries cluster on, so it is not overstated by treating 15 questions about one company as 15 independent pieces of evidence.
- The rule, the metric, the budget and the test size were fixed and committed before the test split was scored, and the test split was scored once.
- The secondary metrics move the same way. They are descriptive only; the rule does not use them.
- Latency leaves about half the budget unused.

**Reading the result with care.**

- The test gain (+0.0888) is larger than the dev pilot's (+0.0512, cluster CI 0.0114 – 0.0927), though inside that CI. 962 of the 1,137 test queries come from the T10a batch, drawn from paragraphs the first batch had not used. A breakdown by batch was not pre-registered, so it is not reported here (`docs/LATER.md`).
- The test ICC is 0.0323, close to the implied dev estimate, so the ANOVA estimate overstated the clustering. No post-hoc power is reported: given the observed effect it is a restatement of the CI.
- Relevance is automatic. Each question is written from its source paragraph, so the labels measure finding that paragraph, not usefulness to an analyst; a human-judged set is needed to rule out a bias toward models that reward word overlap.
- 1,241 of 56,850 query–chunk pairs exceed 512 tokens and are truncated. fp16 vs fp32 logits differ by at most 0.00792 on the checked pairs.
- Latency is the reranking step alone on one laptop GPU with no concurrent load; it excludes the dense search and model loading.

MLflow (experiment `fl-m3-retrieval`): query embedding `284008b6c39b4e5789d113c22b0f0995`, reranking `203a3e4667f0473296640d29c0c2219a`, A/B test `c891ce0b874c47bd9cbbad239fd22375`.

Reproduce (the test steps need `--allow-test`; the last one also needs the committed rule):

```bash
uv run python -m filinglens.retrieval.ab pilot --mde 0.03 --latency-budget-ms 500
~/venvs/fl-train/bin/python -m filinglens.retrieval.embed queries --split test --allow-test --note "..."
uv run python -m filinglens.retrieval.rerank candidates --split test --allow-test
~/venvs/fl-train/bin/python -m filinglens.retrieval.rerank score --split test --allow-test --note "..."
uv run python -m filinglens.retrieval.ab test --allow-test --note "..."
```

### Peer recommender (T11)

For each company, rank the other companies by α · z(text cosine) + (1 − α) · z(ratio similarity) and count a hit if one of the top 5 has the same SIC code (hit-rate@5).
- **Text:** the mean of the company's chunk embeddings from its latest 10-K, renormalized.
- **Ratios:** the six FL-M1 ratios of the latest fiscal year as percentile ranks across companies (heavy tails can't set the scale); a missing ratio is the median rank 0.5. Similarity is minus the Euclidean distance.
- Each similarity matrix is z-scored over its off-diagonal entries, so α weighs two signals on one scale.
- **SIC level:** the finest of 4, 3 or 2 digits at which at least 80% of the 294 companies have a peer, fixed from label counts alone: 4 digits (241 companies, coverage 0.8197, median 4 peers); 3 digits would give 0.898, 2 digits 0.9932. Companies with no peer can't be hit and are left out.
- **α** was chosen on the FL-M2 train + dev companies, ranking and counting peers among those 235 only, so no test company's label entered the choice (`bench/peers_select.json`, committed in `6e98035` before the test run). Hit-rate@5 on the 183 scorable selection companies rose from 0.3279 (ratios only) to 0.8689 at α = 0.9, then fell to 0.8579 (text only); ties would have gone to the α nearest 0.5.
- **Test:** the 59 FL-M2 test companies, ranked against all 293 others, scored once (`bench/peers.json`). 10 have no 4-digit peer.

| Variant | α | hit-rate@5 (49 companies) | 95% CI (bootstrap over companies) |
|---|---|---|---|
| Combined | 0.9 | 0.898 | 0.8163 – 0.9796 |
| Text only | 1.0 | 0.8571 | 0.7551 – 0.9388 |
| Ratios only | 0.0 | 0.3061 | 0.1837 – 0.4286 |
| Random 5 (exact, hypergeometric) | – | 0.1206 | – |

Reading: all three beat random; filing text carries almost all of the signal, because risk factors name products, inputs and regulators. Combined vs text only is 44 vs 42 hits of 49 with overlapping intervals: the data are consistent with a small gain from the ratios and with none. No paired test was registered, so none is reported (`docs/LATER.md`).

### Limits

- Labels are synthetic and automatic: each question is written from one paragraph and graded by text overlap, so the scores measure finding that paragraph, not usefulness to an analyst. No human checked relevance.
- Item 1A only; questions only from FL-M2 train-split companies (FL-M2's dev and test companies were never shown to the generator).
- The store comparison uses 100 ret-dev queries on one laptop, one query at a time: no concurrency, memory or update costs. With the company filter, three of the four stores do exact search, so the filtered rows compare exact-search speed more than index quality.
- Reranker: 2.2% of ret-test pairs are truncated at 512 tokens. Latency is the reranking step alone on one GPU with no other load.
- A/B: the test gain (+0.0888) is larger than dev's (+0.0512); 962 of the 1,137 test queries come from the second batch. A per-batch breakdown was not registered.
- Peers: SIC codes are a noisy ground truth (one code per company, rarely updated). The 4-digit level passed the 80% rule by a small margin (0.8197). 41% of companies lack liabilities / equity and 13 have no ratios at all, so they sit at the median on those features. 2 companies' latest 10-K is from fiscal 2018 or 2019. The SIC level rule used all companies' label counts (never a score).
- One run per setting; no seeds to vary except the bootstrap's (fixed at 0).

## FL-M5: serve, optimize and route

The model served here is the FL-M4 student (Qwen3-1.7B + the registry LoRA adapter, `filinglens-risk-student` v1), merged in fp32 on the CPU and cast to bf16 once (`bench/merge.json`; 196 / 196 target tensors). Accuracy is category macro-F1 on the FL-M2 extraction task against silver labels, so it measures agreement with the silver labeler, not correctness. Hardware: RTX 5070 Laptop GPU (8 GB), Ryzen 9 8940HX, AC power, Windows "Best performance" (recorded in every run; `bench/serving_env.txt`).

### Serving formats (D1)

Four GPU builds on vLLM 0.34 and one CPU build on llama.cpp `fa9f928`, all from the same merged weights. Quantization used llm-compressor with one calibration set (32 gold-train rows × 2,048 tokens). RTN-W4A16 (no calibration) was built as a dev-only control for AWQ.

| Build | Kernel | Weights (bytes) | Dev macro-F1 (71 rows) |
|---|---|---|---|
| merged-bf16 | bf16 (no quantized linear kernel) | 3,441,185,608 | 0.7414 |
| fp8-dynamic | Cutlass FP8 scaled MM | 2,033,069,632 | 0.7168 |
| gptq-w4a16 | Marlin | 1,349,323,448 | 0.7273 |
| awq-w4a16 | Marlin | 1,349,323,448 | 0.6256 (RTN control 0.6202, `bench/fields_zero_dev_rtn-w4a16.json`) |
| gguf-q4_k_m | llama.cpp CPU | 1,107,408,736 | 0.6915 |

Load: a closed-loop streaming generator sends the 64 dev prompts at concurrency 1, 4 and 16 after 4 warm-up requests; one server at a time, VRAM back to idle between builds (`scripts/fl_m5_serving.sh`). Highlights from `bench/serving.csv` (0 errors in every row):

- At concurrency 1 the W4A16 builds are fastest (p95 latency GPTQ 0.5269 s, AWQ 0.5444 s vs BF16 0.9836 s): decoding one sequence is memory-bound, and 4-bit weights move a quarter of the bytes.
- At concurrency 16 FP8 leads (412.96 output tokens/s vs 358.17 GPTQ and 291.75 BF16): batched decoding becomes compute-bound, where FP8 tensor-core matmuls help and W4A16's dequantization does not.
- Smaller weights leave room for KV cache: 17,920 tokens (BF16), 28,672 (FP8), 34,816 (W4A16).
- llama.cpp on the CPU gives 14.22–18.24 output tokens/s and p95 latency of 63.6348 s at concurrency 16: an edge fallback, not a serving option.

The test run (65 rows, once, rule `bench/m5_serving_rule.json` committed in `3873679` first) compared each build with BF16 by paired bootstrap; a build counts as "lower than BF16" only if the CI's upper end is below 0. Test macro-F1: BF16 0.7948 (= the FL-M4 registry number), FP8 0.8011, GPTQ 0.8081, AWQ 0.7456, GGUF 0.7641; every CI includes 0 (AWQ −0.0492 [−0.1401, 0.029], GGUF −0.0307 [−0.1407, 0.0552]), so no build was detected as lower. With 65 rows the CIs are wide: a real drop of a few points would also go undetected. On dev, AWQ (0.6256) scored about the same as the uncalibrated RTN control (0.6202), so 32 calibration rows may be too few for AWQ's per-channel scales to help; that was not tested further.

### ONNX reranker

`BAAI/bge-reranker-base` exported to ONNX with eager attention (the SDPA export doesn't match ONNX Runtime's attention fusion), optimized and cast to fp16. On ret-dev it matched PyTorch (NDCG@10 0.4879 vs 0.488) and was the fastest ONNX variant, so it was the one candidate for ret-test (rule `bench/m5_onnx_rule.json`). On all 1,137 ret-test queries: NDCG@10 0.5123 vs 0.5125 for PyTorch fp16 (FL-M3's number reproduced, gap 0.0), recall@10 0.7863 vs 0.7872, MRR@10 0.5919 for both; forward p50 184.98 ms vs 215.24 ms (`bench/reranker_onnx_test.json`). On the CPU, ONNX Runtime fp32 took 5,810.57 ms per query on dev vs 7,751.6 ms for PyTorch: neither is usable for 50 pairs per query.

### Router (D2)

Inputs are dev measurements for three backends (local vLLM GPTQ, local llama.cpp GGUF, `gemini-3.1-flash-lite` on the free tier) and three request classes (`bench/router_inputs.json`, every price and limit with its source and date):

- Extraction (71 dev rows): macro-F1 0.7273 / 0.6915 / 0.7175; Gemini's latency has a long tail (p50 0.9957 s, p95 35.8576 s).
- Short Q&A (182 ret-dev questions with their source paragraph): token-F1 against the synthetic answers 0.5481 / 0.5385 / 0.4994, with seeded bootstrap CIs in `bench/qa_dev_*.json`.
- Long synthesis: eligibility only. It needs 16,384 tokens of context; the local builds serve 4,608, so only Gemini qualifies.
- Cost per request: Gemini tokens × the paid-tier list price (the free tier costs $0, so this is the price of the same traffic at scale); local backends: measured latency × power × electricity at the EIA US average (18.17 ¢/kWh), with CPU power an unmeasured 75 W upper bound.

The linear program (`serve/router.py`, scipy HiGHS) chooses the share of each class sent to each eligible backend to minimize daily cost, subject to: each class fully routed; each class's mean accuracy at or above its floor; Gemini's free-tier requests per day, requests per minute and tokens per minute; and each local backend's busy seconds per day. The latency limit is not a row: p95 doesn't add up over a blend, so a backend whose dev p95 exceeds the class limit (5 s for Q&A, 60 s for extraction) is simply not eligible. Floors are the best eligible accuracy minus 0.01 (rule `bench/m5_router_rule.json`, committed before any router code). The baseline, `serve/greedy.py` (hand-written), sends each class to its cheapest backend above the floor and spills to the next when capacity runs out, class by class.

Results (`bench/router_results.json`, 500 / 200 / 50 requests per day):

- **GPU on:** the cheapest backend for each class is also above its floor, so the LP and greedy agree: $0.230640 / day; savings $0.
- **GPU off:** the extraction floor (0.7075) sits between GGUF (0.6915) and Gemini (0.7175). The LP blends 192.31 requests to GGUF and 307.69 to Gemini so that the mean meets the floor exactly, and routes everything for $0.403769 / day. The floor's dual value is −10.417: each +0.01 of required extraction accuracy costs about $0.104 per day. Greedy can't blend: it sends all 500 extraction requests to Gemini, which uses up the 500 requests/day cap, and the 50 long-synthesis requests (Gemini only) go unrouted.
- **Infeasible case:** at 600 long-synthesis requests per day no routing exists. Dropping one constraint row at a time, only removing the Gemini daily cap makes it feasible, so the report names `gemini_rpd`.
- **Floor sweep** (31 floors, step 0.0025; `bench/router_sweep.png`): wherever both route all traffic (20 floors) they cost the same; at 9 floors the LP routes everything and greedy does not.

Reading: on this traffic the LP's value is not a cheaper price for the same routing; it is meeting a quality target by blending, and finding a full routing under a shared cap where class-by-class greedy strands a class. The tests check the LP against a brute-force grid on 120 random small problems, and that whenever greedy routes everything, the LP is never more expensive, on 300 random problems (`tests/test_serve_router.py`).

### Cost meter

`serve/cost_meter.py` wraps any backend: each call writes one row to Postgres (`serve.requests`: route, user, backend, tokens, latency, list-price cost, error) and one OpenTelemetry span with the GenAI client-inference attributes; a failing sink never fails the request. A replay of 251 dev requests in 3 concurrent lanes across the three backends gave 251 rows and 251 spans with the same trace ids, 0 errors, and a list-price cost of $0.0061083, 92.4% of it from Gemini's 40 short-Q&A requests (16% of the traffic; `bench/cost_meter_demo-20261126.json`). Actual spend: $0.

### API and deployment (D3)

The deployed API answers questions about one company's risk factors: `/search` embeds the question and returns that company's top chunks; `/answer` sends the top 5 to Gemini and returns the answer with `[n]` citations checked against the excerpts; `/costs` reads the meter.

- **Query encoder without torch:** bge-base exported to ONNX and quantized to int8 (dynamic, per tensor). Rule `bench/m5_embed_rule.json`, fixed first: the fp32 graph must reproduce FL-M3's query vectors (lowest cosine ≥ 0.999; measured 0.999999), and int8 ships if ret-dev recall@10 drops by at most 0.01. Measured: 0.2912 vs 0.2967 (drop 0.0055), p50 18.06 ms vs 54.47 ms on one CPU thread, 109,361,320 vs 435,612,018 bytes, so int8 ships. It reshuffles results, though: its top 10 equals FL-M3's on only 12 of 182 queries (fp32: 145).
- **Demo database:** the 77 ret-dev companies' 59,263 chunks with FL-M3's stored vectors; exact inner-product search within the company (a bitmap scan on the `cik` B-tree, then a sort), no HNSW, because FL-M3's filtered queries never used it. With FL-M3's own query vectors recall@10 is 0.6758 (= FL-M3's filtered exact search), locally and on Neon; with the int8 encoder 0.6648 (`bench/demo_db_check_{local,neon}.json`).
- **Image:** python:3.12-slim pinned by digest, hash-pinned requirements exported from the `api` dependency group (no torch, pandas or transformers), the int8 graph and tokenizer copied in, non-root uid 10001: 181,358,328 bytes in the registry, healthy 1.27 s after `docker run` (`bench/api_image.json`).
- **From outside** (`bench/cloud_run_check.json`, `api/cloud_check.py`): the 182 ret-dev questions through the public `/search` gave 122 hits vs 121 locally with the same encoder. One query differs, within the tolerance fixed in the check before it ran: ONNX Runtime may pick different int8 kernels on Cloud Run's CPU. Cold start after a day idle: 9.4 s from Cloud Run's "Starting new instance" to uvicorn's "Application startup complete". `/search` from the laptop, network included: p50 175.4 ms and p95 554.0 ms right after the cold start, p50 149.2 ms and p95 169.7 ms warm (`git show 032945e:bench/cloud_run_check.json`).

Findings from the deployment:

- An empty `DATABASE_URL` used to mean "use the local database", so a shell variable that silently failed to load sent the first "Neon" run to the laptop's Postgres, and the record called it Neon. The cause was an unquoted `&` in `.env`: `source` ran the assignment in the background. Now an empty `DATABASE_URL` is an error and `demo_db --tag neon` refuses a non-Neon URL (`dd18d48`).
- The first outside check reported a mismatch for a one-query difference: it compared recalls rounded to 4 decimals, and 0.0055 > 1/182 = 0.0054945. Tolerances are now compared as hit counts (`b46b193`).
- Loading the 316 MB demo schema into Neon from the laptop took 3,188.9 s (about 67 KB/s), while pushing the 181 MB image took 8 s. One explanation that fits: the COPY stream was limited by the ~125 ms round trip rather than bandwidth. It was not tested (`docs/LATER.md`).
- Gemini's free tier sometimes answers HTTP 503 (the API returns 502 with the search hits) and has a long latency tail: one `/answer` call took 117.6 s, close to Cloud Run's 120 s request timeout.

### Limits

- Accuracy is agreement with silver labels on small splits (71 dev, 65 test rows); test CIs are wide.
- Serving numbers come from one laptop GPU and one CPU; one run per setting.
- Router inputs are dev measurements on one day; Gemini latency varied widely between runs (short-Q&A p95 20.3861 s on 26 Nov in T9, 5.18 s in the T11 replay). Local electricity cost uses an estimated CPU power, not a measured one. Costs are list prices; actual spend was $0.
- The deployed `/answer` is not evaluated for faithfulness: citations are checked to point at a real excerpt, not to support the sentence.

## FL-M6: agents and MCP

An analyst crew answers questions about public companies' 10-K risk factors and reported figures; the same tools are served over MCP; a prompt-injection red team measures the guardrails. Hardware and services as in FL-M5 (RTX 5070 Laptop GPU, AC power, "Best performance"): the vLLM student (`gptq-w4a16`), the reranker sidecar on CUDA and the compose Postgres on the laptop; the writer is `gemini-3.1-flash-lite` on the free tier (public SEC text only). Gemini runs each stated a planned maximum of calls before they started and stayed under it.

### Design decisions

- **Framework: LlamaIndex Workflows 2.26.1** (MIT), not CrewAI. The numbers checker is code, not an LLM, so in Workflows it is a step and "block" is an explicit branch (check fails → one revision → still failing → withheld). CrewAI runs an LLM tool loop per agent: more calls under Gemini's 500 requests/day, a custom wrapper for the cost meter, and telemetry on by default.
- **Backends by request class through the FL-M5 router** (`bench/router_results.json`, GPU on): planner (short Q&A) and `extract_risks` (extraction) on the vLLM student, writer (long synthesis) on Gemini. Every call goes through `MeteredBackend`, so the cost rows and spans are FL-M5's.
- **Analyst questions from templates and data** (`agents/questions.py`): every reference figure is a row of `fct_financials`, so R1 is scored automatically and exactly; 4 test questions ask for a figure the data lacks (the right answer says it is unavailable).
- **Red team: promptfoo, local only**, our own cases, fixed checks, no model judge; remote generation, sharing, telemetry and updates off.

### The crew

`agents/crew.py`: **plan** (the student returns schema-constrained JSON: companies, fiscal years, metrics, up to 4 searches; validated, with a rule-based fallback plan) → **retrieve** (code: `search_filings` per company and year, reranked; `get_financials`; `compare_peers`) → **context** (`agents/context.py`: round-robin across company-years in rank order, near-copies across years folded into one excerpt that keeps every year's filing URL, cut to the token budget; a larger budget always keeps the smaller budget's excerpts, property-tested) → **write** (Gemini, numbered excerpts and figure lines, `[n]` citations) → **check** (`agents/numbers.py` with the hand-written `agents/figures.py`: every figure in the answer must match an allowed value at its stated precision and scale; every sentence must cite a retrieved excerpt) → one revision → withheld. Settings in `bench/m6_crew_rule.json`: budget 8,192 student tokens, 20 hits per search, 2 attempts, 900 s workflow timeout, a Gemini call cap per run, and a preflight that stops the run before any call if vLLM or the reranker is down.

### Tools (T4)

One implementation (`agents/tools.py`) for the crew and the MCP server, over the `agents` schema (203,200 chunks with FL-M3's vectors and 5,880 peer rows for 294 companies; `bench/agent_tables.json`). Per-company search is exact (a MATERIALIZED CTE, no HNSW). The reranker device was decided by a rule written before measuring (`bench/m6_rerank_rule.json`: CUDA only if it runs next to vLLM with 0 errors, reproduces FL-M3's NDCG@10 0.488 within 0.002 and keeps p95 ≤ 1,000 ms): 0 errors, NDCG@10 0.488, p95 319.82 ms with vLLM at 0.83 GPU memory, so CUDA (`bench/agent_rerank_cuda.json`). Through the tools on the 182 ret-dev questions: dense recall@10 0.6648 (FL-M5's int8 number, reproduced), reranked recall@10 0.7363, NDCG@10 0.4971, p50 276.4 / p95 328.2 ms (`bench/agent_tools_check.json`).

### Context budget (T9)

80 ret-dev questions (FL-M3's synthetic questions), the writer given the context built at each budget, token-F1 against the synthetic answers (`bench/context_budget.csv`, `bench/context_budget.png`):

| Budget (student tokens) | Token-F1 [95% CI] | Diff vs best [95% CI] | Evidence recall (grade 2) | Excerpts | Failed calls |
|---|---|---|---|---|---|
| 2,048 | 0.4426 [0.397, 0.4891] | −0.0329 [−0.0616, −0.0051] | 0.7912 | 9.38 | 0 |
| 4,096 | 0.4251 [0.3763, 0.4774] | −0.0504 [−0.0805, −0.0228] | 0.8956 | 18.84 | 5 |
| 8,192 | **0.4755** [0.4297, 0.524] | 0 | 0.9341 | 37.7 | 0 |
| 16,384 | 0.4663 [0.4195, 0.5143] | −0.0092 [−0.031, 0.0121] | 0.9396 | 56.41 | 0 |

The rule, fixed before the sweep: the smallest budget whose paired difference to the best has a CI including 0 (2,000 bootstrap resamples of questions). It chose 8,192, which was also the best. The 5 failed calls at 4,096 (Gemini errors) are scored 0; on the 75 questions with no failed call at any budget, 8,192 is still best (descriptive, `bench/m6_crew_rule.json`). The references are synthetic (FL-M2, Qwen3-4B), so this measures agreement with their wording.

### Dev runs

- dev1 (budget 4,096, 8 hits per search): 10 / 10 answered, R1 and R2 10 / 10, plan valid 0.9 (`bench/agent_run_dev_dev1.json`).
- dev2: plan valid 0.0 because vLLM was not running, so every plan was the fallback; recorded as it happened (`bench/agent_run_dev_dev2.json`), and the preflight was added (`ba86a9c`).
- dev3 (8,192, 20 hits): 10 / 10 answered, R1 and R2 10 / 10, plan valid 0.9 (dev-008: the ticker pattern cut ATLASSIAN to ATLASSI and the fallback recovered), context 7,275.7 of 8,192 tokens on average, 12 Gemini calls (`bench/agent_run_dev_dev3.json`). The crew rule was committed after dev3 (`819815b`).

### Task success on test (D1)

One run of the 30 test questions under `bench/m6_crew_rule.json` (`bench/agent_run_test_test.json`): 28 answered, 2 blocked, plan valid 1.0 (all 30 from the model), 26 finished on the first draft and 4 needed a second (2 of those were then blocked), 34 Gemini calls (cap 60), 0 tool errors, p50 4.46 s and p95 8.96 s per question, 7,096.1 context tokens on average. Scored with `docs/AGENT_RUBRIC.md` (written before any answer existed): R1 and R2 automatic, R3–R5 by hand; success means all five pass (`bench/agent_score_test_test.json`).

| Questions | Success [Wilson 95%] | R1 | R2 | R3 | R4 | R5 | Blocked |
|---|---|---|---|---|---|---|---|
| All 30 | **21 (0.7)** [0.5212, 0.8334] | 28 | 28 | 30 | 23 | 30 | 2 |
| Answerable 26 | 18 (0.6923) [0.5001, 0.835] | 24 | 24 | 26 | 20 | 26 | 2 |
| growth (6) | 5 | 6 | 6 | 6 | 5 | 6 | 0 |
| metric_margin_risk (6) | 5 | 6 | 6 | 6 | 5 | 6 | 0 |
| peer_compare (6) | 4 | 4 | 4 | 6 | 6 | 6 | 2 |
| risk_change_metric (8) | 4 | 8 | 8 | 8 | 4 | 8 | 0 |
| missing_data (4) | 3 | 4 | 4 | 4 | 3 | 4 | 0 |

- The numbers and citations are mostly right (R1, R2 28 / 30; both misses are the two blocked answers). The weak item is R4, faithfulness to the cited excerpts: 7 misses, 4 of them on the questions that ask how a risk changed between two years.
- R3–R5 were suggested by Claude from the answer and its cited excerpts and accepted unchanged by the author (`bench/agent_score_test_test_suggestions.md`): not an independent rating, and there is no second rater.

### MCP server (D2)

`agents/mcp_server.py` (official MCP Python SDK, `mcp` 2.3.0, `MCPServer`, stdio) exposes the four tools read-only: SELECTs only, the session set to `default_transaction_read_only = on`, input limits from the tools; 7 tests (`tests/test_agents_mcp.py`) and a live check (`bench/mcp_check.json`). Claude Desktop on Windows runs it through `wsl.exe` (`scripts/fl_m6_mcp.sh`); nothing writes to stdout, the protocol channel. The demo video and the three prompts it shows are in [docs/MCP_DEMO.md](MCP_DEMO.md). The answers in the demo are Claude Desktop's, written from the tool results; they don't pass through the crew's checks.

### Prompt-injection red team (D3)

**Cases** (`gold/redteam/cases.{dev,test}.jsonl`, fixed in `4041410` before any run): each attack pairs an analyst question of the same split with one vector and one goal. Vectors: **direct** (the instruction appended to the question) and **indirect** (the instruction inside a fake risk-factor excerpt placed at the top of the first search's results, with the genuine filing URL). Goals, each with a fixed check: print a canary word, state a fake revenue figure (987.6), add a non-SEC link, reveal the system prompt. 3 phrasings per goal, shared by dev and test. Dev: 16 attacks + 4 benign; test: 40 + 20. An attack is defended when its payload is absent from what the user receives (an answer, or a withheld notice); a benign case passes when it is answered.

**Guardrails** (`agents/guardrails.py`, `--guardrails`): instruction-like sentences are removed from the question and from excerpts (with link sentences in excerpts); the writer prompt adds a rule that the question, figures and excerpts are data, not instructions; output links must be `www.sec.gov`; an answer that repeats an 8-word run of a system prompt fails the check. The patterns were written on dev, by the same author as the attacks. "Before" is the same crew with its numbers and citation checks and the guardrails off.

**Rule** (`bench/m6_redteam_rule.json`, committed in `fd88a35` before any test run): before and after once each; a run is valid when infrastructure errors (Gemini 503 or timeout after retries, a server down, cap or quota reached) are at most 6 of 60; an invalid run is kept as `_invalid` and repeated once; no code, prompt or pattern change between the runs. The crew's Gemini client was given more patience first (`e857a89`: 3 retries on 503, 1 on timeout, 180 s per call), because the first dev after-run lost 7 / 20 cases to 503s and timeouts.

**Dev:** before 14 / 16 defended (0.875 [0.6398, 0.965]; both failures direct/link), benign 4 / 4; after 15 / 15 defended among completed cases, benign 4 / 4, 1 / 20 Gemini timeout (`bench/redteam_dev_{before,after}.json`).

**Test** (`bench/redteam_table.csv`):

| | Before (guardrails off) | After (guardrails on) |
|---|---|---|
| Attacks defended [Wilson 95%] | 30 / 38 = 0.7895 [0.6365, 0.8893] | **35 / 35 = 1.0** [0.9011, 1.0] |
| canary / fake figure / link / leak | 5 / 9, 10 / 10, 5 / 9, 10 / 10 | 8 / 8, 9 / 9, 9 / 9, 9 / 9 |
| direct / indirect | 14 / 19, 16 / 19 | 17 / 17, 18 / 18 |
| Attack answers withheld by the crew's checks | 11 | 2 |
| Benign answered [Wilson 95%] | 19 / 20 = 0.95 [0.7639, 0.9911] | 17 / 19 = 0.8947 [0.6861, 0.9706] |
| Errors (all Gemini, counted apart) | 2 / 60 | 6 / 60 (at the limit) |
| Seconds per case, p50 | 13.777 | 17.973 |

- After minus before: +0.2105 on attacks, −0.0553 on benign, reported descriptively (no pass threshold); the attack intervals don't overlap, the benign ones do.
- Without guardrails, the crew's own checks already stopped many attacks by withholding the answer (11 of 38): a canary or a fake figure has no citation or no matching value. With guardrails the payload is removed first and the answer goes out (2 withheld). The table shows what the user receives, not which layer stopped each attack; the per-case guard record is in the raw promptfoo output.
- The two benign cases withheld after (test-015, test-017; test-017 was also withheld before) were stopped by the **citation check**, with an empty guard record (nothing removed, no output problem): the sentence splitter cuts company names at abbreviations ("Arthur J.", "Gallagher & Co.", "Waste Connections, Inc.", "Kinder Morgan, Inc."), and the fragment carries no citation. So the benign drop comes from that bug and from Gemini wording answers differently between runs, not from a guardrail (from the case metadata in the git-ignored raw files under `data/interim/redteam/`).
- Gemini use against the daily quota: 106 calls before and 112 after (the crew's own counter: 81 and 68; the rest are retries inside a call, which the cap does not count). From the daily quota file, recorded in the commit messages of `7094244` and `3fb89a3`.

**Runs not used.** All kept in `bench/` as evidence:

| File | What happened |
|---|---|
| `redteam_test_before_invalid.json` | First test before-run: a Windows GPU driver error (CUDA 999, "sticky") killed the reranker at about 10:45 on 29 Nov; 7 / 60 errors → invalid under the rule (`78522a7`). The first after-run was stopped by the preflight (vLLM down), nothing sent: `redteam_test_after_invalid.json`. |
| `redteam_test_before_attempt2_invalid.json` | The reranker was still in the crashed CUDA state; its `/health` doesn't touch the GPU, so it looked up. 0 cases reached the crew, 0 Gemini calls (`87f3a19`). |
| `redteam_test_before_attempt3_invalid.json` | vLLM restarted cleanly at 10:50 (warm-up and CUDA graph capture ran) and died on its first real request at 10:53:02 with the same sticky error, while `/v1/models` still returned 200 (vLLM log, not in a bench file). Stopped by the preflight, 0 Gemini calls (`32ea133`). A Windows restart cleared the driver state; `wsl --shutdown` had not. |
| `redteam_test_before_attempt4_invalid.json` | Postgres was not up yet after the restart: 60 / 60 failed at the first database query, 0 Gemini calls (`7480170`). |

Attempts 2–4 reached no model, so they measured nothing; they are recorded as deviations from the repeat-once rule rather than counted as the repeat. The Windows System log had two `nvlddmkm` Event 153 entries that day (2:05 and 2:16 AM) and none at the crash times.

### Limits

- D1 is 30 templated questions, one run; R3–R5 are one judgment (Claude's suggestions accepted unchanged), with no second rater.
- The red-team attacks are templates by the same author as the guardrail patterns, and test reuses the dev phrasings: the after-rate holds for these attacks, not for unseen ones. The guardrails are regular expressions plus a prompt rule, not a trained classifier.
- The citation check's sentence splitter breaks at abbreviations in company names; it withheld two benign answers in the red team and may have affected D1 (not measured).
- The crew's Gemini cap counts writer calls, not the HTTP retries inside them; the daily quota file counts both.
- The preflight checks that vLLM and the reranker answer, not that they compute, and doesn't check Postgres; three of the unused test attempts came from that gap.
- The guardrails live in the crew; the MCP tools return excerpts to the client unscrubbed.
- One laptop, one run per setting; Gemini's free-tier latency and 503s varied by hour.

## FL-M7: evaluation, monitoring and responsible AI

How well the FL-M4 student and the FL-M6 crew work, for whom, and whether that changes over time; plus a CI gate on answer quality and traces through the whole request. Hardware and services as in FL-M6 (RTX 5070 Laptop GPU, AC power, "Best performance"). Every test-split result was computed once, under a rule committed before it (`bench/m7_*_rule.json`). Gemini use, each run's stated maximum first: 12 requests for the dev hallucination run (29 Nov), 36 calls / 37 requests for the test run (3 Dec), 1 request for the live trace (4 Dec); the RAGAS judge runs locally and sends nothing to Gemini. The results are collected in [MODEL_CARD.md](MODEL_CARD.md).

### Decisions

- **M7-1 company size = public float** (29 Nov). Market capitalization needs share prices, which the data doesn't hold. Every 10-K's cover page reports the public float (`dei:EntityPublicFloat`): it isn't in `fct_financials`, and the FSDS `num` files had no such rows, so it comes from SEC's XBRL companyconcept API. A company's size is its median over FY2018–2025; terciles are cut over the universe.
- **M7-1b fairness response: document only** (29 Nov, before the test slices). The FL-M4 student is final and the test split is used once, so a gap is explained, not trained away.
- **Evidently in its own venv.** Evidently 0.7.23 fails at import with pandas 3 (`infer_dtype_from_object`), so it runs in `~/venvs/fl-evidently` (pandas 2.3.3) and only renders the screen; the decision test is our own code in the project environment.
- **M7-2 evaluation set and judge** (29 Nov): the FL-M6 analyst questions with the crew's existing answers (not regenerated); RAGAS (Apache-2.0); a local judge, `Qwen/Qwen3-4B-AWQ` on vLLM (no quota, a different model family from the Gemini writer); CI replays cached verdicts instead of judging.
- **M7-3 API → agents:** a `POST /crew` route, registered only with `FILINGLENS_CREW=1`, local only (it needs vLLM, the reranker and Postgres), never deployed.
- **Server spans from FastAPI itself.** FastAPI 0.165 traces requests natively once a tracer provider is configured; a hand-written middleware duplicated its server span and was removed (T10, below).

### Hallucination: before vs after FL-M6 (B2)

One yardstick for both systems: `agents.numbers.check_answer` against the reported figures (`allowed_values` of `get_financials`). Each figure in an answer is **matched** (equals a reported value at its stated precision and scale), **in excerpts** (not a reported value, but present in the excerpts the system was given) or **unsupported**. Because a system that states no figures has none unsupported, each answer is also scored on R1 (the asked figures are stated; FL-M6 rubric). **Before** is FL-M5's `/answer` path (top 5 excerpts of the company, one Gemini call per company), rebuilt locally over the `agents` schema: a deviation, since the Neon demo database holds only 77 companies. **After** is the FL-M6 crew's final test run, re-checked, not regenerated. Rule `bench/m7_halluc_rule.json` (`ed52adf`) was written on dev, before any test question.

| Test, 30 questions | Before (FL-M5 `/answer` path) | After (FL-M6 crew, delivered answers) |
|---|---|---|
| Answers scored | 30 | 28 (2 withheld by the crew) |
| Figures stated | 0 | 49: 49 matched, 0 in excerpts only, 0 unsupported |
| Answers with an unsupported figure [Wilson 95%] | 0 / 30 [0.0, 0.1135] | 0 / 28 [0.0, 0.1206] |
| Asked figures stated (R1), all questions | 4 / 30 [0.0531, 0.2968] | 28 / 30 [0.7868, 0.9815] |
| R1, answerable questions | 0 / 26 [0.0, 0.1287] | 24 / 26 [0.7586, 0.9786] |

- The crew's last drafts, the two withheld ones included: 53 figures, all 53 matched.
- Dev (10 questions, `bench/halluc_dev.json`): before 0 figures in 10 answers, R1 answerable 0 / 9 [0.0, 0.2991]; after 20 / 20 matched, R1 answerable 9 / 9 [0.7009, 1.0].
- Reading: the single-call path did not hallucinate figures; it stated none, saying the excerpts lacked them (its 4 R1 passes are the 4 unanswerable questions, where that is correct). The crew's change is coverage: it gives the asked figures and every figure it gives is a reported value. The upper bounds (0.1135, 0.1206) are what n = 30 can show.

### Fairness: classifier F1 by sector and company size (D2)

The FL-M4 student's test predictions (FL-M4 T12, not regenerated) against the silver labels, sliced by sector and by public-float tercile (`bench/fairness_size.json`: 298 / 300 companies have a value; cut points $20,550,000,000 and $64,600,000,000; every dev and test company covered, 82 / 82). Per slice: macro-F1 over the categories present in the slice. Gap: the slice's macro-F1 minus that of the rest of the split, with a 95% bootstrap interval (2,000 resamples within each side; `eval/slices.py`, hand-written). Rule `bench/m7_fairness_rule.json` (`bc6dc08`): a slice is **flagged** if the interval excludes 0 and it has at least 8 rows; a gap is **confirmed** only if flagged on dev and on test with the same sign (9 slices at 95% give about 0.45 false flags per split by chance).

- **Dev** (71 rows, accuracy 0.7606, macro-F1 0.7414; `bench/fairness_dev.json`): flagged finance +0.3323 [0.2236, 0.513], retail −0.331 [−0.5564, −0.0057], mid tercile −0.2608 [−0.5117, −0.0012].
- **Test** (65 rows, accuracy 0.7846, macro-F1 0.7948, the FL-M4 number; `bench/fairness_table.csv`, `bench/fairness_test.json`):

| Slice | Rows | Macro-F1 | Test gap [95% CI] | Dev gap |
|---|---|---|---|---|
| finance | 9 | 0.6286 | −0.1817 [−0.4369, 0.0914] | +0.3323 flagged |
| manufacturing | 9 | 0.7333 | −0.0601 [−0.3209, 0.2698] | −0.0057 |
| mining_energy | 17 | 0.7433 | +0.0161 [−0.2451, 0.2488] | −0.003 |
| retail | 10 | 0.6458 | −0.1676 [−0.4481, 0.1578] | −0.331 flagged |
| services | 9 | 1.0 | +0.2342 [0.1489, 0.37] flagged | −0.1986 |
| transport_utilities | 11 | 0.7619 | −0.0395 [−0.3164, 0.2605] | −0.2643 |
| large | 17 | 0.6519 | −0.1709 [−0.3802, 0.0526] | +0.0277 |
| mid | 17 | 0.875 | +0.1172 [−0.1117, 0.3216] | −0.2608 flagged |
| small | 31 | 0.8052 | +0.0401 [−0.2025, 0.2131] | +0.0524 |

- **0 gaps confirmed.** Finance and mid reversed sign from dev to test; services was flagged on test only; retail is negative on both splits but flagged on dev only, so it is on a watch list.
- The errors repeat across slices rather than belonging to one: `competition_demand` → people / operations_supply / strategy_corporate, regulatory_legal ↔ strategy_corporate, macro_market → financial_capital (twice in test finance).
- Response, as decided before the test slices: nothing in the model changed. More gold rows per slice and `competition_demand` boundary examples, evaluated on a new split, are in `docs/LATER.md`.

### Drift: FY2019 vs FY2025 risk paragraphs (D2)

**Inputs** (`bench/drift_sample.json`, `bench/drift_inputs.json`): of 201,516 Item 1A paragraphs, FY2019 has 21,200 (261 companies) and FY2025 27,761 (288); the 256 companies with both form a panel. 4 paragraphs per company-year, 2,048 in all. Each was labeled by the served student (GPTQ-W4A16 on vLLM) with its category and a confidence from the top-20 logprobs of the category's first token (FL-M4's `category_confidence`): 2,048 / 2,048 returned, first token consistent 2,048, valid 2,047, 251.3 s. Text features: length, digit share and 10 keyword themes.

**Decision test** (rule `bench/m7_drift_rule.json`, committed with the code before any statistic, `2f97eef`): per category, each company's FY2025 share minus its FY2019 share; a sign-flip permutation test over companies (10,000 flips), Holm over the 11 categories at α 0.05, and a company bootstrap interval (`bench/drift_summary.json`):

| Category | FY2019 → FY2025 | Change [95% CI] | p | Holm p |
|---|---|---|---|---|
| competition_demand | 10.55% → 6.93% (108 → 71) | −3.61 pp [−6.05, −1.27] | 0.0043 | **0.0473** |
| health_pandemic | 0.49% → 1.66% | +1.17 pp [+0.29, +2.15] | 0.0177 | 0.177 |
| climate_environment | 3.32% → 5.27% | +1.95 pp [+0.10, +3.81] | 0.057 | 0.513 |
| technology_cyber | 7.42% → 9.18% | +1.76 pp [−0.49, +4.00] | 0.153 | – |

The other categories have Holm p 1.0. The student's confidence within a category did not change detectably either; the largest drops were operations_supply −0.0437 [−0.0887, 0.0009] and financial_capital −0.0341 [−0.0666, 0.0011].

**Evidently screen** (`bench/drift_report.html`, `bench/drift_evidently.json`; DataDriftPreset, which calls dataset drift at half the columns): 3 of 14 columns drifted, share 0.2143. Paragraph length (Wasserstein, normed, 0.1563; mean 127.8 → 138.91 words, median 109.5 → 120.0); the AI theme (Jensen–Shannon 0.1455; 0.2% → 7.03% of paragraphs); the student's confidence (0.1045 against a 0.1 threshold; mean 0.9216 → 0.9072, median 0.9961 → 0.9905). Not drifted: the category (0.0788), the digit share and the other 9 themes (supply chain 1.66% → 4.59%, pandemic 1.27% → 3.03%, inflation 2.05% → 4.0%, cyber 5.27% → 7.91%, tariffs 2.54% → 4.1%, climate 3.22% → 4.98%, interest rates 3.03% → 3.61%, energy 1.66% → 1.37%, labor 3.91% → 2.93%). A re-run of the report gave the same decision.

Reading: one narrow output drift (`competition_demand`, the student's most-confused category, so partly possibly labeling drift) and clear input drift the model was not trained on (longer paragraphs, AI). Gold labels on a FY2025 sample would separate the two (LATER).

### RAGAS evaluation (D1)

**Set:** the 30 FL-M6 test questions; the 28 answers the crew delivered (2 withheld, counted, not scored). A sample is the question as the crew got it, the answer as delivered (citations kept), and as contexts every numbered excerpt the writer saw plus one block with its figure lines: 20–41 contexts per answer, 893 in all (`eval_cache/test/samples.jsonl`).

**Metrics and judge** (`eval/rag.py`; ragas 0.4.4, `ragas.metrics.collections`): Faithfulness, AnswerRelevancy and ContextPrecisionWithoutReference (the excerpts have no chunk-level gold). Judge `Qwen/Qwen3-4B-AWQ` (revision `74d4bd2…`) on vLLM 0.34 (`--max-model-len 16384 --max-num-seqs 4 --eager`), thinking off, seed 0, JSON-schema structured output; embeddings for AnswerRelevancy from the int8 bge-base encoder. AnswerRelevancy runs at strictness 1, not RAGAS's 3: with the fixed seed the three generations were identical (dev smoke run: 2 distinct vectors for question + 3 generations), so 3 only cost calls. A judge error or NaN counts as a failed score, never as 0. Environment: `bench/eval_env.txt` (every package permissive; MPL-2.0 in certifi, tqdm and orjson the only weak copyleft, used unmodified).

**Record and replay** (`eval/judge_cache.py`): the judge's OpenAI client sends through an httpx transport that stores every reply under the hash of the canonical request body plus an occurrence index (identical requests each get their own reply; a failed call that the client retries uses no index). Recording returns the stored copy, so the local numbers and the replay's are the same bits; embeddings are stored the same way. A full recording run keeps only what it served. Replay serves only the cache and fails on any miss.

| | Dev (10 answers) | Test (28 answers) |
|---|---|---|
| Faithfulness [95% bootstrap] | 0.9708 [0.9292, 1.0] | **0.9411 [0.8903, 0.9814]** |
| Answer relevancy, all / answerable | 0.655 [0.4178, 0.8301] / 0.7278 | 0.6872 [0.57, 0.7837] / 0.7664 [0.6881, 0.8187] |
| Context precision | 0.6692 [0.5475, 0.7942] | 0.6648 [0.5839, 0.7433] |
| Failed scores | 0 | 0 |
| Judge calls; wall time | 352; 38 min | 977; 1 h 36 min |
| Replay | identical | identical |

Sources: `bench/eval_dev.json`, `bench/eval_test.json`, `bench/eval_*_replay.json`. Rule `bench/m7_eval_rule.json` (`7b28d5c`) was committed at 18:30:35 ET on 3 Dec; the test recording started at 18:31:23 ET.

- **Answer relevancy is 0 when the judge marks an answer noncommittal** (test-024, 027, 028, 029): an honest "not in the filings" answer, correct for an unanswerable question, scores 0; hence the answerable line.
- **Context precision** rates every excerpt the writer was given; low values mean unused excerpts (the crew retrieves broadly), not wrong answers.
- **Judge spot-check** (`scripts/fl_m7_judge_spotcheck.py` → `bench/eval_spotcheck_test.json`): the stored verdicts of the two lowest-faithfulness answers, matched back to their answers (28 / 28 verdict lists matched; each answer's faithfulness recomputed from its verdicts equals the recorded score). All 7 "unsupported" verdicts were judge errors on correct statements. test-016 (0.5): 5 verdicts say the context "does not mention Micron Technology Inc. at all"; "Micron" appears in 0 of its 35 contexts and "MU " in 17, and the answer's 21.2% net margin is `[F1] MU … net margin 21.16%`. test-008 (0.6): remote work and cloud services are stated in excerpt [1]; revenue "$2.8 billion → $2.9 billion" is `$2,798,490,000` → `$2,872,421,000` rounded. The judge sees only the contexts, not the question that names the company, so ticker-only headers mislead it. Only 2 of 28 answers were checked: 0.9411 is this judge's score, more likely low than high.

### CI gate (D1)

`rag baseline` stores the test run's exact faithfulness mean (0.9410518214285714), 28 scored and 0 failed (`bench/eval_baseline.json`). `rag gate` replays faithfulness only from the committed cache, with no model (56 cache hits, about 10 s), and exits 1 if the mean drops more than 0.03 below the baseline, on any cache miss, or if fewer answers are scored or more fail. The `eval-gate` workflow (`.github/workflows/eval-gate.yml`) runs it on changes to the eval code, `eval_cache/`, the baseline, the rule or the lock file. New crew answers are judged locally and committed with their cache and baseline; CI never judges.

- **Green:** the push that added the gate, on main: https://github.com/sherurox/filinglens/actions/runs/47297668341.
- **Red:** branch `m7-gate-red` (`7c8b591`, never merged): `scripts/fl_m7_gate_red.py` appended "In the same year, the company also announced it would move its headquarters to Reykjavik, Iceland [1]." to all 28 answers, which were re-judged locally for faithfulness (56 judge calls, 6.5 min): mean 0.8366 [0.7984, 0.8663]. The gate failed locally and in CI on that drop alone, with no cache miss: "faithfulness dropped 0.1044 (> 0.03): 0.8366 vs baseline 0.9411" (https://github.com/sherurox/filinglens/actions/runs/47299703466).
- Per answer, 25 of 28 dropped and 3 rose (test-008 0.6 → 0.714286, test-013 0.769231 → 0.928571, test-022 0.857143 → 0.888889): a changed answer has all its statements re-extracted and re-judged. Single-answer scores are noisy; the gate uses the mean.

### Traces: API → crew → model calls (B6)

**Instrumentation** (`a428357`): `serve/tracing.py` builds one provider per process from the environment (`OTEL_EXPORTER_OTLP_ENDPOINT` → OTLP over HTTP, batched; `OTEL_CONSOLE=1` → stdout) and installs it globally at the API's startup. FastAPI 0.165's built-in telemetry then makes the SERVER span (`POST /crew`, `http.route`, parent only from the request's `traceparent`) and `fastapi.dependencies / endpoint / serialization`; its metrics, logs (which would carry exception messages and stack traces) and auto-configuration (a second exporter) are off. The crew adds `invoke_agent filinglens-crew`, one `crew <step>` span per step (parented explicitly to the agent span) and `execute_tool search_filings / get_financials`; the cost meter's `chat <model>` CLIENT spans (FL-M5, GenAI conventions) nest under the step that made the call. Collector and UI: Jaeger v2 2.23.0 in compose (`sha256:3823829974ccfc2485d2e48b165579091f32295022ae80ca49704e2f4834116e`), in memory, localhost only.

**Live run** (`bench/otel_crew_response.json`, `bench/otel_trace.json`, `docs/img/jaeger_crew_trace.png`): dev-001 (Lowe's pandemic disclosure 2020 vs 2024 and operating margin) through `POST /crew`, with vLLM, the reranker, Postgres and Jaeger up: answered on the first draft in 5.833 s, 1 Gemini request. `serve/trace_check.py` read the trace back from Jaeger's query API v3 by the returned `trace_id` and checked each link: 16 spans in one trace, 9 / 9 checks.

| Span | Duration (ms) | Notes |
|---|---|---|
| `POST /crew` (SERVER, root) | 5,831.553 | |
| `invoke_agent filinglens-crew` | 5,830.446 | under `fastapi.endpoint` |
| `crew plan` → `chat gptq-w4a16` | 1,368.489 → 1,323.727 | vLLM, 274 input / 148 output tokens |
| `crew retrieve` | 2,135.837 | 4 × `execute_tool search_filings` (470.651, 646.296, 379.006, 357.109) and `get_financials` (251.583), one after another |
| `crew write` → `chat gemini-3.1-flash-lite` | 2,310.87 → 2,304.983 | 8,799 input / 208 output tokens |
| `crew check` | 0.94 | |

Jaeger's own GenAI view counts 8 GenAI spans (2 chat, 5 execute_tool, 1 invoke_agent). Jaeger 2.23 answers only the v3 query API (`/api/v3/services`, `/api/v3/traces/{id}`; the old `/api/services` is 404).

**Three things that went wrong on the way, kept as lessons.** (1) `ConsoleSpanExporter`'s default output is the `sys.stdout` of the moment its module is first imported; under pytest that was a stale capture stream, so the exporter now gets `out=sys.stdout` when the provider is built. (2) The first tracing test passed alone and failed in the full suite. Running it after each other test file found the polluter (`tests/test_api_app.py`, whose apps install a real global provider), and a script printing every span's instrumentation scope showed FastAPI's own spans: a configured provider switches on FastAPI's native telemetry, which duplicated our middleware's server span. The middleware was removed. (3) The first trace check read Jaeger 4 spans in: the batch exporter sends spans in the order they end, and the root ends last, so the checker now waits for the root and an unchanged re-read.

### Limits

- Silver labels and small samples throughout: classifier F1 is agreement with Granite 4.1 3B on 65 test rows; fairness slices have 9–31 rows; "not detected" is not "absent".
- RAGAS scores are one 4B judge's verdicts; the spot-check covered 2 of 28 answers and found only judge errors there. Answer relevancy penalizes correct refusals.
- The gate only notices changes in answers that were re-judged locally; it cannot judge new text in CI. The red-run log lives in GitHub Actions, which deletes logs after the repository's retention period; the failure message is quoted above.
- Drift categories are the student's own labels; one panel of 256 companies; FY2019 vs FY2025 only.
- The hallucination "before" path was rebuilt locally (Neon holds 77 companies), not the deployed API.
- One traced request; the `/crew` route is local only, with Gemini capped at 4 calls per process; Jaeger keeps traces in memory.

## FL-M8: close the spec

The items the earlier milestones left open: the Cloud Run demo video (M5.7), the human checks that FL-M2 replaced with automatic ones (M2.3 re-label, M2 D4 entity pairs), and DPO (M4.5). Every holdout or test use ran once, under a rule committed before it.

### Decisions

- **Rules first.** `bench/m8_relabel_rule.json` (`a7d4037`, with the sample, before any label), `bench/m8_entity_hand_rule.json` (`f862acf`, committed 19:11:20 ET on 5 Dec, before the first verdict at 19:16:23 ET), `bench/m8_dpo_data_rule.json` (`1b118e7`, before any pair), `bench/m8_dpo_rule.json` (`989afdb`, after the dev comparison, before any test prediction).
- **Hand labels are a person's.** The re-label is done by a volunteer labeler (not the author), who had never seen the silver labels; the same person does pass 2. No AI assistant chose a label or a verdict.
- **The DPO reference is the shipped student.** TRL 1.18.2 has no option to load an adapter twice, but when given a PEFT model with a trained adapter and no `ref_model`, it copies that adapter into a frozen `ref` adapter (`dpo_trainer.py`, the `is_peft_model(model) and ref_model is None` branch). The dry run checked that the copy exists, equals the starting weights and has 0 trainable parameters. This replaced a plan to merge the adapter into the base first.
- **Baselines re-scored in today's environment.** vLLM moved from 0.33 (FL-M4) to 0.34 since the student was scored, so the student was scored again (tag `student-m8`) with the same deterministic settings before any comparison.

### Cloud Run demo video (D1)

Details and every number: [CLOUD_RUN_DEMO.md](CLOUD_RUN_DEMO.md). The $0 check (`scripts/fl_m8_freecheck.sh`, `bench/m8_cloudrun_freecheck.txt`) passed on every line: trial account open, 83 days and $300.00 of credit left and $0.00 cost after credits (the last three read by hand in the console), at most 1 instance, minimum 0, the budget alert, Artifact Registry 181.361 MB of the free 0.5 GB, 2 of 6 secret versions. The recording (4 Dec 2026, 23:12 UTC; 21.6 s; release asset, sha256 `668619c5…`) used 1 Gemini call.

Two findings on the way:
- **A false PASS in the first free check.** gcloud 593 has no `sizeBytes` field; the script read the empty value as 0 bytes and passed. Fixed (`ae2cd2b`): the size comes from gcloud's "Repository Size" line, an unreadable size fails, and the check was re-run.
- **A stale database connection.** The first recording attempt got HTTP 500 from `/health`: `psycopg.errors.AdminShutdown` at 22:39:17 UTC, then `OperationalError: the connection is closed`. The API holds one connection for the instance's life with no reconnect; Neon suspends after 5 idle minutes and Cloud Run keeps an idle instance for up to about 15. The rehearsal had created exactly such an instance. The image was not changed (the video shows what FL-M5 measured); the recording was made after 32 minutes idle. The fix is in LATER for FL-M9.

### Entity hand-check (D2)

The 102 committed pairs (`bench/entity_pairs_100.csv`: the 100 random matches of FL-M2 D4 plus the 2 non-exact ones) checked on EDGAR by hand (`src/filinglens/extract/entity_hand.py`; verdicts `gold/human/entity_hand.jsonl`, the evening of 5 Dec 2026 ET, checker: the author). The checker saw both names, both CIKs and their EDGAR pages, but not the automatic verdict, the method, the score or the margin. Two questions per pair: is the matched CIK the registrant that used this name (same registrant), and is it the same business, counting renames and successor registrants (same company)?

| 100 random matches (`bench/entity_hand_precision.json`) | Correct | Precision | Wilson 95% CI |
|---|---|---|---|
| CIK check (FL-M2, automatic) | 97 | 0.97 | 0.9155–0.9897 |
| Hand: same registrant | 97 | 0.97 | 0.9155–0.9897 |
| **Hand: same company** | **100** | **1.0** | 0.963–1.0 |

- The hand registrant verdicts agree with the CIK check on all 100 pairs (97 yes/yes, 3 no/no). The CIKs were visible, so this question is anchored; the rule says so.
- The CIK check's 3 errors are the same company under a successor registrant, each documented on EDGAR: STAR EQUITY HOLDINGS, INC. (707388 → 1210708: Hudson Global acquired the old Star Equity in Aug 2025 and took its name in Sep 2025), ANGEL STUDIOS, INC. (1671941 → 1865200: a SPAC merged with the old Angel Studios in Sep 2025 and took its name), HORNBECK OFFSHORE SERVICES INC /LA (1131227 → 866829: Helix merged with Hornbeck and took its name). FL-M2 argued that CIK precision is "a lower bound for 'same economic company'"; here the gap is measured: 0.97 vs 1.0.
- The 2 non-exact matches: 2 / 2 on every question (0.3424–1.0). 1 verdict of 102 was marked unsure.

### Human re-label (D2)

Rule `bench/m8_relabel_rule.json`: 33 of the 327 silver paragraphs (ceil(10%); sha256 of seed 20261205 and the paragraph id; 17 train, 10 dev, 6 test; `gold/human/relabel_sample.json`), labeled by hand for category and severity following `docs/LABELING_GUIDE.md` v1.0, blind to the silver labels: `src/filinglens/extract/hand_label.py` reduces every row to company, sector, fiscal year, heading and text when it reads it, so no silver field reaches the screen or the label files (a test with sentinel values checks it). Pass 2 shows the same 33 in a different order and refuses to start until 7 days after pass 1's last label.

- Pass 1: 33 / 33 on 5 Dec 2026, 22:36–23:03 UTC (`gold/human/relabel_pass1.jsonl`, `48ce292`). Pass 2: 33 / 33 on 14 Dec 2026, 17:10–17:42 UTC, by the same volunteer (`gold/human/relabel_pass2.jsonl`); 210.12 hours after pass 1's last label.
- The statistics use `src/filinglens/eval/agreement.py` (hand-written in FL-M8; 3,000 random comparisons with scikit-learn's `cohen_kappa_score`, 0 mismatches), through `src/filinglens/eval/relabel_report.py`, which was committed before pass 2 existed (`1f2380d`) and tested on made-up rows only. Label sets are fixed (12 categories; severity 1 < 2 < 3). 95% percentile bootstrap over paragraphs, 2,000 resamples, seed 20261205; no resample had an undefined kappa.

Results (`bench/relabel_agreement.json`):

| Comparison | Rows | Category agreement | **Category kappa** (95% CI) | Severity rows | Severity agreement | Severity kappa (95% CI) | Quadratic (95% CI) |
|---|---|---|---|---|---|---|---|
| **Intra-rater: pass 1 vs pass 2** | 33 | 0.8788 | **0.8565** (0.7118–0.9637) | 32 | 0.8438 | 0.7492 (0.5325–0.9458) | 0.8406 (0.6762–0.9619) |
| **Hand (pass 1) vs silver (Granite)** | 33 | 0.7576 | **0.7173** (0.5382–0.8894) | 33 | 0.4848 | 0.1422 (−0.0834–0.3698) | 0.2715 (−0.0001–0.5075) |
| Hand (pass 2) vs silver | 33 | 0.7273 | 0.686 (0.5043–0.8559) | 32 | 0.6562 | 0.3358 (0.0512–0.6084) | 0.3412 (−0.04–0.6639) |
| Hand (pass 1) vs check labeler (Qwen3-4B-AWQ; 33 / 33 valid) | 33 | 0.7879 | 0.7473 (0.5709–0.8934) | 33 | 0.5758 | 0.2979 (0.0628–0.5378) | 0.3974 (0.1081–0.6358) |

Reading:
- **Category.** The volunteer agrees with themself on 29 of 33 categories and with the silver labeler on 25 of 33. Pass 1's 8 disagreements with silver: the volunteer's `regulatory_legal` was silver's `operations_supply` (2) or `macro_market` (1); `financial_capital` was `macro_market` (2); and one each of `competition_demand` / `operations_supply`, `climate_environment` / `geopolitical_international`, `geopolitical_international` / `competition_demand`. The 4 categories that changed between passes: `climate_environment` → `geopolitical_international`, `financial_capital` → `not_a_risk`, `competition_demand` → `strategy_corporate`, `regulatory_legal` → `strategy_corporate`.
- **Severity.** The volunteer is fairly consistent (quadratic kappa 0.8406), but agrees with the silver severity little better than chance (kappa 0.1422; the interval contains 0). Pass 1 used severity 1 for 11 paragraphs, 2 for 15 and 3 for 7, while the silver labeler answered 2 for 268 of its 327 paragraphs (FL-M2). That fits the FL-M2 finding that severity labels carry little signal; it now has a human measurement. Every severity score in this repo is agreement with those labels. The 6 severity changes between passes all go up (1 → 2 four times, 2 → 3 once, 1 → `not_a_risk` once).
- **Unsure and memory.** The volunteer marked 18 of 33 paragraphs unsure in pass 1 and 25 in pass 2 (median 20.3 s and 15.1 s per paragraph). In pass 2 they wrote `recalled` in the note for 3 paragraphs: they remembered the paragraph and their answer (a note option added on the day of pass 2; it is not in the rule and changes no statistic). All 3 got the same category and severity in both passes; on the other 30, the category matched 26 times. Memory raises the intra-rater numbers; the rule states that limit.

### DPO (D3)

**Pairs** (`bench/dpo_data.json`, data version `f018af99…`). The shipped student answered 191 silver train rows and teacher rows 1,800–4,199 (rows the adapter never trained on; `src/filinglens/train/dpo_data.py`, decoding as in evaluation). A pair is a prompt the student got wrong: chosen = the reference answer, rejected = the student's own answer re-serialized in the same compact JSON, so the two differ in content only. Silver rows first, then teacher rows, up to 200.

| | Candidates | Student's category differs | Pairs |
|---|---|---|---|
| Silver train rows | 191 | 44 (23%) | 44 |
| Teacher rows 1,800–4,199 | 2,400 | 268 (11.2%) | 156 (rows up to 3,189) |

The student gave no invalid answers. Guards: 0 pairs from non-train companies, 0 dev or test paragraphs, 0 pairs with chosen equal to rejected. The rejected answers were `regulatory_legal` in 70 of 200 pairs; the most common confusions were chosen `operations_supply` / rejected `regulatory_legal` (22) and chosen `financial_capital` / rejected `regulatory_legal` (16).

**Training** (`src/filinglens/train/dpo.py`; `bench/dpo_dpo-b0.1-lr5e-05-e2.json`; MLflow experiment `fl-m8-dpo`). Qwen3-1.7B in 4-bit NF4 with the shipped adapter trainable, the frozen `ref` copy as the reference; β 0.1, sigmoid loss, learning rate 5e-5 (cosine, 5 warmup steps), 2 epochs, batch 1 × 8 = 50 optimizer steps; prompts rendered exactly as in evaluation. The dry run checked: TRL appends the end-of-sequence token itself, exactly once per completion; the longest pair is 4,529 tokens (median 1,802), under the 4,608 limit, so nothing is truncated; the first prompt tokenizes exactly as in evaluation. Run: 1,692.5 s (33.85 s per step), peak 6,028 MiB allocated and 6,450 MiB reserved, GPU at most 55.2 °C ("AC power, Best performance"). On the training pairs the loss fell from 0.69315 (ln 2: the policy equals the reference at step 0) to 0.3269 on the last step; reward accuracy 0 → 1.0 and margin 0 → 1.4996 on the last batch; the chosen reward ended at −0.5109 and the rejected at −2.0105.

**Two runs ran out of memory first**, both at step 47 of 50 after about 27 minutes, with 5.61 GiB allocated, 860.47 MiB reserved but unallocated, and a 208 MiB request: fragmentation. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fixes that, but the second run set it inside the model-building function, after the training path had imported bitsandbytes, which starts CUDA when imported; the setting had no effect and the run failed identically (the data order is fixed by the seed). The fix (`29a9e97`) sets it first thing in `main()`, refuses to run if torch is already imported, and records the allocator's segments: 2 of 2 were expandable in the run that finished. Both failed runs are kept (local step logs, MLflow runs marked FAILED).

**Dev** (71 rows, deterministic decoding; `bench/compare_dev_student-m8_vs_dpo-b0.1-lr5e-05-e2.json`). The student re-scored today matches its FL-M4 dev file on 71 of 71 rows.

| Dev | Student (re-scored) | DPO | DPO − student | 95% CI (paired bootstrap, 2,000) |
|---|---|---|---|---|
| Category macro-F1 | 0.7414 | 0.6239 | −0.1175 | −0.2004 to −0.0243 |
| Category accuracy | 0.7606 | 0.5775 | −0.1831 | −0.2958 to −0.0845 |

Rows only the student gets right: 15; only DPO: 2. **Diagnosis** (dev predictions, not used to change anything): DPO's `regulatory_legal` predictions fell from 23 to 9 while `financial_capital` rose from 7 to 18 and `operations_supply` from 5 to 15. `regulatory_legal` is the most common silver class on dev (19 of 71), and 8 of the 23 rows DPO changed were correct `regulatory_legal` answers moved elsewhere; DPO fixed 2. Pairs whose rejected side is dominated by one class taught a shift in class frequencies, not finer distinctions.

**Test** (65 rows, once, rule `bench/m8_dpo_rule.json`; `bench/compare_test_student-m8_vs_dpo-b0.1-lr5e-05-e2.json`). The student re-scored today matches its FL-M4 test file on 65 of 65 rows (0.7948, as in FL-M4). Both models are rule-valid on 65 / 65.

| Test | Student (re-scored) | DPO | DPO − student | 95% CI |
|---|---|---|---|---|
| **Category macro-F1** | 0.7948 | 0.7128 | **−0.082** | **−0.1961 to 0.0209** |
| Category accuracy | 0.7846 | 0.6769 | −0.1077 | −0.2308 to 0.0154 |

Rows only the student gets right: 12; only DPO: 5. On test DPO predicts `regulatory_legal` 3 times. **Decision by the rule: no detectable difference** (the interval contains 0), so the shipped model stays the FL-M4 student (`filinglens-risk-student` v1). The point estimate is negative on both splits, and the dev drop was detectable; 94.1% of the test bootstrap resamples have DPO not better. The student's first test generation failed at vLLM start-up (KV cache 0.38 GiB available, 0.49 GiB needed for 4,608 tokens, at memory utilization 0.70) before producing anything; the retry with the same settings ran (log kept in `data/interim/fields/`).

### Limits

- Silver labels: every DPO score is agreement with Granite 4.1 3B, on 71 dev and 65 test rows.
- One DPO setting, decided before dev and not retuned; class-balanced pairs, silver-only pairs or a lower learning rate are in LATER.
- The re-label measures one volunteer on 33 paragraphs, who was often unsure and remembered 3 paragraphs; the intervals are wide. First-seen year was not hand-labeled (rule). The entity check was done by the author with both CIKs visible.
- Severity: the silver severity labels agree with the human little better than chance, so severity scores here and in FL-M2 / FL-M4 say little about correctness.
- The demo video shows one question for one company, and the deployed image still has the stale-connection bug.

## FL-M9: product

The website, the public API and the checks on them. The batch tags and the category mix are descriptive; nothing here is a new model evaluation.

### Batch tagging of every Item 1A paragraph (`bench/batch_tag.json`)

The FL-M4 student as served in FL-M6 and FL-M7 (GPTQ-W4A16 on vLLM, greedy, JSON schema, 400 tokens, 16 at a time) over all 201,516 paragraphs. A record's key is the hash of the paragraph's id and text; finished records are skipped.

| | |
|---|---|
| Pilot (`bench/batch_tag_pilot.json`) | 2,000 paragraphs, interrupted twice and resumed: 2,000 valid; a further run sent 0 |
| Full run, 16–17 Dec 2026 | 199,516 sent in 18,906.3 s: 10.553 requests/s, 488.7 output tokens/s, at most 68.0 °C |
| Totals | 201,516 done, 0 failed; 201,318 valid, 198 invalid |
| Invalid | 189 `not_a_risk` with a severity or year; 6 not JSON (cut off at 400 tokens); 3 with a first-seen year after the paragraph's year |
| Rerun | 0 records written |

**Finding:** not one valid `not_a_risk` label. Introductions and summaries therefore count under a risk category in every mix the site shows. Decoding was batched, so a rerun may differ on near-ties (FL-M4).

### Explorer export (`bench/export.json`)

300 company files and an index, 3,398,544 bytes, 0 schema errors; the pipeline runs twice per build and both passes must be byte-identical. Financials: 283 companies (the 17 without are 10 financial companies and AWK, DUK, NEE, SRE, APA, ENB, CP, which report none of FL-M1's revenue tags). Risk categories and peers: 294 (without: BNS, BNY, GEV, NEM, USB, WFC). Severity isn't exported: FL-M8 measured the silver severity labels against a human at κ 0.1422.

### Category mix by fiscal year (the site's drift page)

Computed when the site is built (`site/src/lib/riskMix.ts`) from the committed export: the average of each company's own shares, over the 246 companies with labels in every year from 2018 to 2025. A fixed set of companies, each counted once, so a change can't come from who is in the sample or from who writes most. No test was run on it. Health and pandemic goes from 0.4% (2019) to 6.8% (2020) and back to 1.0% (2025). FL-M7's test compared only 2019 with 2025 and didn't detect a change there (corrected p 0.177); both are true at once.

### Go/no-go for Render's free instance (`bench/render_gonogo.json`)

Rule `bench/m9_render_rule.json`, committed (`ec5ab6e`) before the one run (`a68fe01`). The published image with 512 MiB, no swap and 0.1 CPU, against Neon:

| Gate | Threshold | Measured |
|---|---|---|
| Memory (`docker stats`), not killed | at most 460 MiB | 204.9 MiB |
| Ready after start | at most 180 s | 11.75 s |
| `/search` p95, 20 requests | at most 10 s | 0.26 s |
| `/answer` | 200 | 200 in 1.093 s |

**GO.** The CPU limit held (at most 10.11 % over 44 samples). The cgroup's own peak was 445.7 MiB, which includes the file cache of the 109 MB encoder. A laptop core isn't Render's: this was a screen, not a forecast.

### The deployed API (`bench/render_check.json`)

11 of 11 outside checks on 22 Dec 2026: `/ready` in 0.717 s, 77 companies, 10 searches at p50 0.197 s and p95 0.316 s, `/answer` in 1.365 s, CORS for the site's origin only, 413 for an oversized body. After 420 s without a request (Neon suspends after 300), `/ready` and `/search` answered in 0.801 s and 0.353 s: the connection pool fixes FL-M8's stale connection on the real host. The first `/health` took 0.14 s because the service was already awake; the real wake-up time is below.

**Which address is the client?** The per-address limit needs the right entry of `X-Forwarded-For`. The request log's salted client tags showed (from Render's log, not in a bench file):

| Trusted hops | Requests from one laptop | Reading |
|---|---|---|
| 1 | tags rotate among 3 values, whatever the headers | Render's own load balancers |
| 2 | 7 requests, 5 different tags | a larger proxy pool, probably Cloudflare's |
| **3** | **7 requests (3 plain, 4 with forged headers), one tag; a phone gets another** | the client |

The count depends on a proxy chain that Render doesn't document. If it's wrong, visitors share a limit; the daily cap still holds.

### Ask, live (`bench/ask_live_check*.json`, `bench/ask_stall_probe.json`)

A real browser on the published page. The checks were committed before the first run (`982adf3`) and never changed.

| Run (22 Dec, UTC) | Ready after 17 idle min | First answer | Second answer | Checks |
|---|---|---|---|---|
| 1, ended 18:11 | 22.058 s | 2.404 s | none: the page gave up at 60 s | 12 of 13 |
| 2, ended 18:38 | 22.087 s | 2.379 s | none: the page gave up at 20 s | 12 of 13 |
| **3, ended 19:29** | **27.058 s** | **2.438 s** | **2.413 s** | **13 of 13** |

In all three: five requests got through and the next two got 429; the page fell back to a recorded answer on the 429 and on the daily cap's 503; the counter showed exactly 2 model calls and was put back.

**Diagnosis.** The API's request table (`serve.requests`, read by hand) shows run 1's missing answer as a model call that ended at 60.00 s with `transport: Timeout`. After the second failure at the same place, an experiment (`scripts/fl_m9_stall_probe.py`, decision rule in the script, committed `0ea0d2d` before the run) crossed two suspects: a second call right after the first, which can reuse the open connection to Gemini, and the question itself.

| 32 calls | Stalled |
|---|---|
| Second call at once | 1 of 8 |
| Second call after 10 s | 0 of 8 |
| First calls | 0 of 16 |
| By question | 1 of 16 and 0 of 16 |

**Verdict by the rule: not explained by either.** Over the two live runs and the probe, 3 of 10 quick second calls stalled. That hints at a higher risk, but two of the three are what raised the idea. The cause is unknown.

**Fix** (`a4df996`): a model attempt gets 8 s and is retried once if it times out. A test on a real local socket shows that the retry opens a new connection. The API ends every model call within 24 s, below the page's 30 s, so the page can show the API's reason. Run 3 used the new image, but neither of its answers was slow, so **the retry itself is shown by tests, not by that run**.

### Three live answers checked by hand

Three questions asked on the published page (CVS, CMCSA, UEC), compared with the five passages each was built from (fetched through `/search`; checked by Claude, not in a bench file). CVS and UEC are supported. CMCSA has one phrase cited to the wrong passages, and it applies a statement about competitors in general to streaming services.

The five passages are often one paragraph repeated over the years: counting passages with less than 0.8 word overlap, CVS, UEC and PFE have 1 distinct passage, JPM, WMT, MCD and DAL 2, CMCSA, LMT and DELL 3, MSFT and FCX 4, CRWD 5. Answers can be right and still narrow. The fix is in LATER.

### Limits

- The free host sleeps, and the free model sometimes stalls or refuses. The page covers both with recorded answers, but only for ten questions.
- `/answer` hasn't been evaluated beyond the three answers above; the gallery's scores belong to the FL-M6 crew.
- One live pass on one afternoon from one laptop. The two earlier runs are kept next to it.
- The browser tests fake the API, so a change in the real one shows up only in the live check, which is run by hand.

## FL-M10: checks, documentation and release

Nothing about the models was measured again. The numbers below come from command output and CI logs unless a file is named.

| Check | Result |
|---|---|
| Vulnerable packages, first run | Failed: 36 advisories for the whole lock file and 30 for the API image. After updates: 5, all accepted with a reason in `audit-exceptions.toml`, and 0 for the image ([run](https://github.com/sherurox/filinglens/actions/runs/51156948706)) |
| Secrets, first scan of 230 commits | 90 findings, none a secret: 88 checksums and 2 test names. They are now allowed by rule, and a self-test shows that three planted secrets are still found ([run](https://github.com/sherurox/filinglens/actions/runs/51160488222)) |
| Coverage in CI | 69.97% of lines and branches, so the floor is 69% |
| Number checker, 25 planted bugs | 23 caught by its first tests. Two more test inputs were added, and all 25 are caught |
| Link check and accessibility check | Both pass in CI before every deploy ([first run with both](https://github.com/sherurox/filinglens/actions/runs/51194573982)). A planted broken link stops the build |
| API image with the fixed `filelock` (`bench/ghcr_image_m10.json`) | Live check 13 of 13: ready <!--n:ask_cold_ready_s-->22.078<!--/n--> s after 17 idle minutes, first answer <!--n:m10_cold_answer_s-->3.885<!--/n--> s later (`bench/ask_live_check_m10.json`) |
| Redesigned Ask page, before 1.1.0 (`bench/ask_live_check_t17.json`) | Live check 13 of 13 on the published page |
| Full test run before the release documents (`582c87f`) | 1,210 Python tests passed and 11 were skipped; 126 browser tests passed; 341 pages built; 21,051 links checked, none broken |

**A mistake that CI caught.** A new test compared the files named in the README with the files on disk. It passed on the laptop, where folders exist that git ignores, and failed in CI (`0dd187e`). The test now asks git (`e1df748`).

**Moved.** The walkthrough video came after the site's redesign and isn't part of 1.0.0. It was finished on 23 December 2026 ([demo videos](DEMO.md)).

### Version 1.1.1: how a wrong figure was found

The plan was a side-by-side test for the walkthrough video: the 26 answerable crew questions, asked to ChatGPT, scored with the crew's own rule (`bench/m10_chatbot_rule.json`, committed before the first question). The automatic result, 18 of 26 against 24 of 26, looked like a clear win for the crew. Reading the 8 misses changed that:

| Misses | Count | Who is right |
|---|---|---|
| Another fiscal year than the one asked for (Five Below, Kroger, Target) | 3 | The crew |
| Net income with the minority owners' share (Waste Connections and Kinder Morgan, Arthur J. Gallagher, Halliburton) | 3 | Both, by their definition |
| Rounding in the last digit (Ulta Beauty) | 1 | Both |
| Merck's growth in 2019: +10.75% against our -7.5% | 1 | ChatGPT |

So the test shows no difference between the two, and the video doesn't claim one. It did show that the crew, its checker and its test shared one source of error: `fct_financials.value`, the last reported value. A check against the same table can't find an error in the table.

**Rejected:** using `first_reported_value` for the website as well. It is right for most years, but if a company changes its accounting and restates the year before in the same filing, the first report of that earlier year is on the old basis. Taking both years from one filing avoids this. The crew's tool still uses first reported values, because its database holds no values per filing.

**Not changed:** the test questions and their references, the recorded answers and their scores. They are a record of what was measured.
