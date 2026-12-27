# Tech report: small models on public filings

*FilingLens 1.1.1, 24 December 2026. Author: Shreyas Khandale. Developed with AI assistance; the [provenance record](../PROVENANCE.md) says which parts.*

[Download this report as a PDF](https://sherurox.github.io/filinglens/tech-report/filinglens-tech-report.pdf)

## Abstract

FilingLens reads the annual reports of 300 US companies, sorts their risk paragraphs into categories, and answers questions about them with links to the source. It was built by one person on one laptop with an 8 GB GPU, for $0 in services. This report describes the system and what was measured.

The main results: a 1.7B model distilled from an 8B one reached a category macro-F1 of <!--n:student_test_f1-->0.7948<!--/n--> on the test set, up from <!--n:base_test_f1-->0.6525<!--/n--> with a prompt alone, and no difference from its teacher was detected. A reranker raised NDCG@10 from <!--n:ab_before-->0.4238<!--/n--> to <!--n:ab_after-->0.5125<!--/n-->. A crew of agents whose numbers are checked by code passed <!--n:crew_success-->21<!--/n--> of <!--n:crew_questions-->30<!--/n--> test questions, and all <!--n:figures_matched-->49<!--/n--> figures it stated matched our table. One of them was still wrong, because the table was; section 5.4 explains it.

These scores have limits that matter. The labels were written by a model, the test sets are small, and a human agreed with the severity labels little better than chance. Section 6 says what the results do and do not show.

## 1. Introduction

A 10-K is the annual report that US public companies file with the SEC. Its Item 1A lists what the company thinks could go wrong. The text is public, long, and repetitive: many paragraphs return year after year with small changes, and companies in the same industry use nearly the same words.

Three questions guided the work:

1. Can a model small enough for a laptop learn to sort these paragraphs as well as a larger one?
2. Can questions about filings be answered so that every figure is right and every statement has a source?
3. Can the result be offered to the public without paying for servers?

The project's contribution is not a new method. It is a complete system built from known parts, with decision rules fixed before each test, and with the failures reported next to the successes.

## 2. Data

| Data | Amount |
|---|---|
| Annual reports, fiscal years 2018 to 2025 | <!--n:tenk_filings-->2,258<!--/n--> filings of <!--n:export_companies-->300<!--/n--> companies |
| Reported values from the SEC's Financial Statement Data Sets | <!--n:fsds_num_rows-->113,996,783<!--/n--> rows over <!--n:fsds_quarters-->35<!--/n--> quarters |
| Risk paragraphs of at least 30 words | <!--n:corpus_paragraphs-->201,516<!--/n--> from <!--n:paragraph_filings-->2,198<!--/n--> filings of <!--n:paragraph_companies-->294<!--/n--> companies |
| Search passages | <!--n:embed_rows-->203,200<!--/n--> |

The companies are 50 from each of six sectors, taken roughly from the largest down. Downloads were limited to 8 requests a second; the SEC allows 10.

**Splits are by company.** Paragraphs of one company never appear in both training and test data, because the same paragraph often returns in the next year's report.

**Labels are "silver".** A 3B open model (Granite 4.1) labeled 327 paragraphs from a written guide: one of 11 risk categories, a severity from 1 to 3, and the year the risk first appears. A second model labeled them again. The two agreed on category at a Cohen's kappa of <!--n:kappa_models_category-->0.697<!--/n-->, but on severity at only <!--n:kappa_models_severity-->0.303<!--/n-->. Every classification score in this report therefore means "agrees with the silver labels".

## 3. System

The system has two halves. The batch half needs a GPU, memory and hours, and writes files. The public half is a static website and one small API on free hosting. This split is why the public half fits in 512 MB of memory: under the free host's limits the API peaked at <!--n:api_mem_peak_mib-->204.9<!--/n--> MiB.

```mermaid
flowchart LR
  accTitle: Figure 1, the system
  accDescr: SEC filings become reported values and risk paragraphs. A student model, taught by a larger teacher, tags every paragraph. Values and tags are written as one file per company, from which the website is built. The public API searches passages of the same text.
  sec["SEC<br/>filings"] --> values["Reported values<br/>Spark, Iceberg, dbt"]
  sec --> text["Risk paragraphs<br/>and passages"]
  text --> student["Student model, 1.7B<br/>taught by an 8B teacher"]
  values --> files["One file<br/>per company"]
  student --> files
  files --> site["Website"]
  text --> api["API behind Ask<br/>search, then a hosted model"]
```

*Figure 1. Everything before the website and the API runs once.*

## 4. Methods

### 4.1 Rules before tests

Each comparison followed the same steps: settings were chosen on development data, a decision rule was written and committed, and the test data was used once. Differences were judged with paired bootstrap intervals. An interval that includes zero is reported as "no difference detected". Runs that failed or were repeated are kept in the repository with their reason.

### 4.2 Distillation

The teacher is Qwen3-8B [1], run on free cloud GPUs. It labeled <!--n:teacher_pool-->7,200<!--/n--> training paragraphs. A filter fixed in advance kept <!--n:teacher_kept-->6,259<!--/n-->: valid answers, with a confidence of at least 0.9, and no conflict with simple keyword rules. The student is Qwen3-1.7B, trained with QLoRA [2] on teacher labels in the spirit of knowledge distillation [3]. A memory-saving loss function made examples of up to 4,096 tokens fit: training reserved at most <!--n:sft_peak_mib-->4,180<!--/n--> MiB.

One detail changed the evaluation. With requests answered in batches, the same model gave different answers to the same prompts from run to run, although sampling was off. The differences were as large as those between training settings. All comparisons of models therefore answer one request at a time.

### 4.3 Retrieval

Passages and questions are embedded with bge-base [4]. Every search is limited to one company. A cross-encoder (bge-reranker-base) then reorders the best 50 passages. Whether to use it was decided by an offline A/B test with an interval computed over companies, because questions about one company are related. The test questions were generated from paragraphs by a model and graded automatically.

### 4.4 Serving and routing

The student was served in five number formats, among them GPTQ [5] and AWQ [6] at 4 bits, with vLLM [7] on the GPU and llama.cpp on the CPU. A linear program sends each type of request to the cheapest of three places that meets an accuracy floor, within the daily limit of the free hosted model.

### 4.5 The crew

The crew answers one question in four steps (Figure 2).

The checker compares every figure in a draft with the reported values, at the precision the draft uses, and requires a source for every sentence. Guardrails remove sentences that look like instructions from questions and passages, and allow links to the SEC only.

```mermaid
flowchart LR
  accTitle: Figure 2, the analyst crew
  accDescr: A planner splits the question. A retriever collects passages and reported figures. A writer drafts an answer. A checker made of code accepts it, sends it back once, or withholds it.
  plan["Planner<br/>student model"] --> get["Retriever<br/>passages and reported figures"]
  get --> write["Writer<br/>hosted model"]
  write --> check{"Checker, code only:<br/>figures and sources correct?"}
  check -->|"no, first time"| write
  check -->|yes| out(["Answer with sources"])
  check -->|"no, again"| stop(["Answer withheld"])
```

*Figure 2. The checker is a program, not a model.*

## 5. Results

### 5.1 The small model

| Model | Category macro-F1, <!--n:m2_test_rows-->65<!--/n--> test paragraphs |
|---|---|
| Student model with a prompt, not trained | <!--n:base_test_f1-->0.6525<!--/n--> |
| Teacher, 8B | <!--n:teacher_test_f1-->0.783<!--/n--> |
| **Student, 1.7B, distilled** | **<!--n:student_test_f1-->0.7948<!--/n-->** |

The student beat the untrained model by <!--n:student_vs_base_diff-->0.1423<!--/n--> (95% interval <!--n:student_vs_base_low-->0.0276<!--/n--> to <!--n:student_vs_base_high-->0.2621<!--/n-->). Its difference from the teacher is <!--n:student_vs_teacher_diff-->0.0118<!--/n--> (<!--n:student_vs_teacher_low-->-0.0513<!--/n--> to <!--n:student_vs_teacher_high-->0.0876<!--/n-->): none detected.

**More data did not help.** On development data, 1,500 teacher labels gave <!--n:dev_student_f1-->0.7414<!--/n-->, and all <!--n:teacher_kept-->6,259<!--/n--> gave <!--n:dev_all_rows_f1-->0.6411<!--/n-->. With more labels, the student agreed more with the teacher, including where the teacher disagrees with the silver labels.

**Preference training did not help either.** DPO [8] with <!--n:dpo_pairs-->200<!--/n--> pairs changed the test score by <!--n:dpo_test_diff-->-0.082<!--/n--> (<!--n:dpo_test_low-->-0.1961<!--/n--> to <!--n:dpo_test_high-->0.0209<!--/n-->). On development data it was clearly worse. The first student stayed.

### 5.2 Serving

| Format | Tokens/s, 16 at once | Single request, 95th percentile (s) | Test macro-F1 |
|---|---|---|---|
| BF16 | <!--n:bf16_tokens_per_s_c16-->291.75<!--/n--> | <!--n:bf16_p95_c1-->0.9836<!--/n--> | <!--n:bf16_test_f1-->0.7948<!--/n--> |
| FP8 | <!--n:fp8_tokens_per_s_c16-->412.96<!--/n--> | <!--n:fp8_p95_c1-->0.6332<!--/n--> | <!--n:fp8_test_f1-->0.8011<!--/n--> |
| GPTQ, 4 bits (used) | <!--n:gptq_tokens_per_s_c16-->358.17<!--/n--> | <!--n:gptq_p95_c1-->0.5269<!--/n--> | <!--n:gptq_test_f1-->0.8081<!--/n--> |
| AWQ, 4 bits | <!--n:awq_tokens_per_s_c16-->358.93<!--/n--> | <!--n:awq_p95_c1-->0.5444<!--/n--> | <!--n:awq_test_f1-->0.7456<!--/n--> |
| GGUF, 4 bits, CPU | <!--n:gguf_tokens_per_s_c16-->18.24<!--/n--> | <!--n:gguf_p95_c1-->4.8413<!--/n--> | <!--n:gguf_test_f1-->0.7641<!--/n--> |

No loss against BF16 was detected for any format, but with <!--n:m2_test_rows-->65<!--/n--> paragraphs a loss of a few points would go unseen. The router's program saved nothing when the GPU was on. With the GPU off, it found a place for all requests, where a greedy rule left <!--n:greedy_unrouted_long-->50<!--/n--> without one.

### 5.3 Retrieval

- **The company filter matters most.** It raised the share of development questions with a right passage in the top 10 from <!--n:recall_all-->0.2967<!--/n--> to <!--n:recall_company-->0.6758<!--/n-->.
- **The reranker is worth its time.** NDCG@10 rose by <!--n:ab_gain-->0.0888<!--/n--> (<!--n:ab_low-->0.0669<!--/n--> to <!--n:ab_high-->0.1099<!--/n-->) on <!--n:ab_queries-->1,137<!--/n--> test questions, at <!--n:rerank_p95_ms-->246.63<!--/n--> ms for the 95th percentile.
- **A vector index was the wrong tool.** With the filter, an HNSW index [9] returned too few results in <!--n:hnsw_starved-->47<!--/n--> of 100 searches. Exact search within one company took <!--n:pgvector_filtered_p95_ms-->3.44<!--/n--> ms in Postgres at the 95th percentile.

### 5.4 The crew

<!--n:crew_success-->21<!--/n--> of <!--n:crew_questions-->30<!--/n--> test questions passed all five points of a rubric (95% interval <!--n:crew_low-->0.5212<!--/n--> to <!--n:crew_high-->0.8334<!--/n-->). The weakest point was faithfulness to the cited passage, with <!--n:crew_r4-->23<!--/n--> passes. All <!--n:figures_stated-->49<!--/n--> figures in delivered answers matched the project's table. One of them was wrong all the same: the table compared a restated year with an unrestated one, an error that affected <!--n:restated_companies-->57<!--/n--> companies and was fixed in version 1.1.1. An automatic evaluation with RAGAS [10] and a local 4B judge gave a faithfulness of <!--n:eval_faithfulness-->0.9411<!--/n-->.

In a red-team test with planted instructions, <!--n:redteam_before_defended-->30<!--/n--> of <!--n:redteam_before_n-->38<!--/n--> attacks were stopped without guardrails and <!--n:redteam_after_defended-->35<!--/n--> of <!--n:redteam_after_n-->35<!--/n--> with them. Harmless questions answered went from <!--n:benign_before-->19<!--/n--> of <!--n:benign_before_n-->20<!--/n--> to <!--n:benign_after-->17<!--/n--> of <!--n:benign_after_n-->19<!--/n-->.

### 5.5 A human check

One volunteer labeled <!--n:relabel_rows-->33<!--/n--> of the silver paragraphs, without seeing the labels. Agreement with the silver categories was reasonably good (kappa <!--n:kappa_hand_silver_category-->0.7173<!--/n-->). Agreement on severity was close to chance (<!--n:kappa_hand_silver_severity-->0.1422<!--/n-->), although the volunteer was consistent with their own second pass (<!--n:kappa_hand_twice_severity-->0.7492<!--/n-->). The severity labels are therefore not used in the product.

### 5.6 The product

The student labeled all <!--n:tagged_paragraphs-->201,516<!--/n--> paragraphs; the main run took <!--n:batch_wall_s-->18,906.3<!--/n--> seconds. The website shows a page for each of the <!--n:export_companies-->300<!--/n--> companies. The public API answers questions about <!--n:demo_companies-->77<!--/n--> of them, at most 100 answers a day. In a live check, it woke from sleep in <!--n:ask_cold_ready_s-->22.078<!--/n--> s. Two earlier live checks failed: in each, one answer never came, and the first was traced to a stalled call to the hosted model. The cause of the stall is unknown; a time limit and one retry were added.

## 6. Limits and threats to validity

- **Agreement is not correctness.** The classification scores compare one model with another model's labels. The human check supports the categories, but it is one person and <!--n:relabel_rows-->33<!--/n--> paragraphs.
- **Small tests.** With <!--n:m2_test_rows-->65<!--/n--> paragraphs and <!--n:crew_questions-->30<!--/n--> questions, only large differences are visible. "No difference detected" doesn't mean "equal".
- **Selection.** The student was the best of several on development data, which flatters that score. The single test run doesn't have this problem.
- **Judgment calls.** Three of the five rubric points were suggested by an AI and accepted unchanged by the author. There was no second rater.
- **Generated questions.** The retrieval questions were written from the paragraphs they should find. Real questions are likely harder.
- **Related attacks.** The red-team attacks and the guardrails have the same author. The result doesn't cover new kinds of attack.
- **One machine.** Speeds come from one laptop, mostly from one run per setting.
- **Live answers are not evaluated.** The public Ask page uses a simpler path than the crew. Its citations show where a passage comes from, not that it supports the sentence.
- **Large companies only.** Nothing here has been tested on small companies or on other kinds of filings.

## 7. Cost and reproducibility

No service was paid for. The cloud parts used free plans and one free trial, and no payment card is stored with the current hosts. The laptop and its electricity are not counted. The [costs page](COSTS.md) lists every resource and how to remove it.

Every marked number in this report is compared with its measurement file on each push. The evaluation of the crew can be replayed without a model, a GPU or an account. [Reproduce](REPRODUCE.md) describes three levels of checking, and says what will not come out the same.

## 8. What comes next

In order of expected value:

1. **Human labels** for a new test set, large enough to see differences of a few points.
2. **An evaluation of the live answers,** and passages that are not the same paragraph from different years.
3. **Comparison questions.** Four of the crew's seven faithfulness failures were about how a risk changed between two years.
4. **Examples that are not risks,** so that the student can say so.

## References

1. Qwen Team. *Qwen3 Technical Report.* 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
2. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
3. G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
4. S. Xiao et al. *C-Pack: Packed Resources For General Chinese Embeddings.* 2023. [arXiv:2309.07597](https://arxiv.org/abs/2309.07597)
5. E. Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* 2022. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
6. J. Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* 2023. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
7. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
8. R. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
9. Y. Malkov, D. Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* 2016. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
10. S. Es et al. *Ragas: Automated Evaluation of Retrieval Augmented Generation.* 2023. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
