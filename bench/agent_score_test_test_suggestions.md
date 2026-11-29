# FL-M6 test run: suggested hand scores (R3-R5)

Suggested by Claude, which also helped build the crew, so these are **not an independent judgment**. The author reviewed every row in `scripts/fl_m6_hand_score.py` and accepted or changed each suggestion; the sheet's R3/R4/R5 and note columns hold the author's final scores, and the `suggested_*` columns keep the suggestions.

Source sheet: `bench/agent_score_test_test.csv` as written by `agents.score auto` (sha256 prefix `11d3456ffc71`); rubric `docs/AGENT_RUBRIC.md` (`362d4ff2b5ec`).

**Rule for change claims, applied to every row:** Change claims ('new', 'added', 'expanded', 'removed', 'unchanged') are judged from the excerpt headers: a claim that something is new in (or gone from) a year is supported when that year's shown excerpts are on the question's risk theme and the other year's shown excerpts on the theme do not contain it; it is contradicted when the cited excerpt is labelled near-identical in both years.

Figures were not re-checked here (R1 is automatic).

| qid | suggested R3 R4 R5 | reason for any 0 | evidence checked |
|---|---|---|---|
| test-001 | 1 1 1 | - | Checked [6][8][12] (2020 closures, traffic, DCs), [5] (2024 conflicts, macro), [4][10] both years; 'removed by 2024' accepted under the change rule. |
| test-002 | 1 1 1 | - | [1] is labelled near-identical in both years and names fuel prices; margins from F1-F3. |
| test-003 | 1 0 1 | R4: says AI-attack language was added in 2025, but cites [9], which is shown as near-identical in 2022 and 2025. | Other claims match [3][13][19][21]. |
| test-004 | 1 0 1 | R4: calls [17] a new 2025 risk factor, but [13] (both years) already refers to that risk factor by title; [2] (auto loans) does not support '2022 did not contain it'. | - |
| test-005 | 1 0 1 | R4: says the Gen-AI/upskilling text was added by 2025, but cites [7], which is shown as near-identical in 2019 and 2025. | [5] sustainability factor accepted as 2025-only. |
| test-006 | 1 0 1 | R4 (borderline): says the inflation disclosure 'remained consistent', but cites [36], an inflation passage shown only in 2023. | If you read 'remained consistent' as covering only [11][17][20], make R4 = 1. |
| test-007 | 1 1 1 | - | AI and privacy-law content in [5][7][13] is 2025-only; [4] (both years) lacks it; third-party providers in [4]. Borderline only in treating privacy laws as part of the cyber theme. |
| test-008 | 1 1 1 | - | [1] (2023) has remote work, cloud, Russia/Ukraine/Israel; [2] (2019) malware and unauthorized access; GDPR/CCPA in [9][25][27] accepted as new under the change rule (borderline, same as test-007). |
| test-009 | 1 0 1 | R4: [2] says global conditions COULD lead to supply-chain shortages (via a downturn); the answer says operations HAVE BEEN impacted by them, and reverses the cause. | [1][6][8] match. |
| test-010 | 1 1 1 | - | All claims found in [1][2][8][10]. |
| test-011 | 1 1 1 | - | All claims found in [1][3][4][8][10][16]. |
| test-012 | 1 1 1 | - | All claims found in [1]-[5][7][8][19]. |
| test-013 | 1 1 1 | - | All claims found in [1][2][3]. |
| test-014 | 1 1 1 | - | All claims found in [1][5]; 'forced a shift' to low-sulfur fuel is a fair reading of 'as a result of changes in regulations'. |
| test-015 | 1 1 1 | - | Both margins given; WCN claims in [1][3][5]; KMI claims in [2][6][8][10]. |
| test-016 | 1 1 1 | - | MU claims in [2][4][6][12][20][24][26][30]; RTX claims in [11][23][27][31][33]. |
| test-017 | 1 1 1 | blocked: draft scored; failure comes from the block (R1/R2). | Draft claims found in [4][7][23][36]. |
| test-018 | 1 1 1 | - | ARMK claims in [1][5][9]; ULTA claims in [2][4][16]. |
| test-019 | 1 1 1 | blocked: draft scored; failure comes from the block (R1/R2). Draft ends with a bare '[2][3][4]'. | Draft claims found in [1]-[4]. |
| test-020 | 1 1 1 | - | ADSK claims in [1][7][9][11]; PAYX claims in [2][6][8][20]. |
| test-021 | 1 1 1 | - | [3] is labelled 2021 and 2022 and says what the answer says. |
| test-022 | 1 1 1 | - | Claims found in [2][6][10][12][14][16][18][20][24][26][32]; 'increasing dependence on cloud' is a light paraphrase of [20]. |
| test-023 | 1 1 1 | - | Claims found in [2][4]. |
| test-024 | 1 1 1 | - | Claims found in [7][9][11][13]. |
| test-025 | 1 1 1 | - | Claims found in [9][13]; Q1 2020 'not expected to be material' matches [13]. |
| test-026 | 1 0 1 | R4 (borderline): the question asks what the 2020 10-K says; the last sentence cites [24], which is shown only in the 2019 10-K. | Other claims match [9][11][15]. If you read that sentence as not attributed to 2020, make R4 = 1. |
| test-027 | 1 0 1 | R4 (borderline): [15] says 'new technologies'; the answer adds 'including generative AI', which [15] does not say. | Says revenue is unavailable and states no value (R3). Other claims match [1]-[4][25]. |
| test-028 | 1 1 1 | - | Says revenue is unavailable; all claims in [1]. |
| test-029 | 1 1 1 | - | Says revenue is unavailable; claims in [1][2]. |
| test-030 | 1 1 1 | - | Says revenue is unavailable; claims in [1][2][3][20]. |

## What the 0s have in common

- **Near-copy folding hides small additions (test-003, test-005).** The context builder folds a later year's paragraph into an earlier one when 80% of its content words overlap (the FL-M3 rule), and labels the excerpt as near-identical in both years. A paragraph that gained one sentence (here, about AI) passes that test, so the writer sees the added sentence under a both-years label and still calls it new. For change questions, folding needs a sentence-level diff, not a paragraph-level overlap.
- **Possibility stated as fact, or wording added (test-009, test-027):** the writer turned 'could' into 'has' and added 'generative AI' to a sentence about new technology.
- **Year scope (test-004, test-006, test-026):** a claim about one year resting on an excerpt from the other year, or a 'new'/'unchanged' claim the excerpts do not show.

## Outcome

The author accepted all 30 suggestions unchanged (the R3-R5 columns equal the suggested_* columns), so the hand items are in effect a single AI judgment, not an independent human one.
