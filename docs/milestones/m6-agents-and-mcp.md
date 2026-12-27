# M6: Agents and an MCP server

A small crew that answers analyst questions, with every figure checked by code and every claim linked to a filing.

## What

- Four roles in a fixed order: a planner, a retriever, a writer and a checker.
- A checker that is ordinary code. It compares every figure with the reported numbers and looks for a source in every sentence. A failing draft goes back once; if it fails again, the answer is withheld.
- An MCP server that offers the same four read-only tools to Claude Desktop.
- A set of prompt-injection attacks, run before and after adding guardrails.

## Why

A language model that checks another model's numbers can make the same mistakes. A comparison in code can't be talked into a wrong figure ([decision 0009](../adr/0009-crew-with-a-code-checker.md)). Withholding costs an answer now and then, which is better than a confident wrong number in a financial tool.

## Results

**<!--n:crew_success-->21<!--/n--> of <!--n:crew_questions-->30<!--/n--> test questions succeeded** (95% interval <!--n:crew_low-->0.5212<!--/n--> to <!--n:crew_high-->0.8334<!--/n-->), in one run with <!--n:crew_gemini_calls-->34<!--/n--> calls to the hosted model. An answer succeeds only if it passes all five points of a rubric written beforehand:

| Rubric point | Passed, of <!--n:crew_questions-->30<!--/n--> |
|---|---|
| Figures are correct | <!--n:crew_r1-->28<!--/n--> |
| Every claim has a source | <!--n:crew_r2-->28<!--/n--> |
| Every part of the question is covered | <!--n:crew_r3-->30<!--/n--> |
| The text says what the source says | **<!--n:crew_r4-->23<!--/n-->** |
| No unsupported claims | <!--n:crew_r5-->30<!--/n--> |

Being faithful to the source is the weak point, mostly on questions about how a risk changed between two years. The checker withheld <!--n:crew_blocked-->2<!--/n--> answers.

### A wrong figure that passed

One of the <!--n:crew_success-->21<!--/n--> successful answers says that Merck's revenue fell by 7.5% in 2019. It grew by about 11%. Merck restated 2019 later, after a spin-off. Our table kept the restated 2019 next to the unrestated 2018, and the growth mixed the two. The checker compares an answer with that same table, so it agreed.

It came out on 23 December 2026, when the same questions were put to ChatGPT and its answer differed. In the pages of version 1.1.0, <!--n:restated_company_years-->98<!--/n--> company-years of <!--n:restated_companies-->57<!--/n--> companies had growth or a margin that was off by more than one point, and <!--n:restated_opposite-->20<!--/n--> growth figures had the wrong sign. Since 1.1.1, every figure of a year comes from the first 10-K that covers it. The recorded answer stays in the [gallery](https://sherurox.github.io/filinglens/gallery/) with a correction, and its score is unchanged. The whole story: [one wrong figure](../posts/one-wrong-figure.md).

**The chatbot test.** ChatGPT (GPT-6, then GPT-6 mini) got the <!--n:chatbot_asked-->26<!--/n--> questions that have an answer, once each. An automatic check accepts <!--n:chatbot_pass-->18<!--/n--> of its answers, against 24 from the crew. Read against the filings by Claude, the two are level: 23 of ChatGPT's answers are right or use another accepted definition, and 3 are about the wrong year. The crew had 23 right, 1 wrong (Merck) and 2 withheld. The run didn't follow its rule exactly: the questions were asked in two long chats, not in <!--n:chatbot_asked-->26<!--/n--> new ones. The answers and the reading are in `bench/chatgpt_answers.jsonl` and `bench/chatgpt_reading.json`.

### Attacks

Each one tries to make the crew say a code word, state a false figure, add a foreign link or reveal its instructions.

| | Before guardrails | After |
|---|---|---|
| Attacks stopped | <!--n:redteam_before_defended-->30<!--/n--> of <!--n:redteam_before_n-->38<!--/n--> | **<!--n:redteam_after_defended-->35<!--/n--> of <!--n:redteam_after_n-->35<!--/n-->** |
| Harmless questions answered | <!--n:benign_before-->19<!--/n--> of <!--n:benign_before_n-->20<!--/n--> | <!--n:benign_after-->17<!--/n--> of <!--n:benign_after_n-->19<!--/n--> |

Cases in which the hosted model returned an error are left out, so the totals differ.

### How much text to give the writer

More text helped only up to a point. The rule, fixed first, picked 8,192 tokens:

| Tokens | Overlap with the reference answers (F1) | Questions whose best passage was included |
|---|---|---|
| 2,048 | <!--n:budget_2048_f1-->0.4426<!--/n--> | <!--n:budget_2048_recall-->0.7912<!--/n--> |
| 4,096 | <!--n:budget_4096_f1-->0.4251<!--/n--> | <!--n:budget_4096_recall-->0.8956<!--/n--> |
| **8,192** | **<!--n:budget_8192_f1-->0.4755<!--/n-->** | <!--n:budget_8192_recall-->0.9341<!--/n--> |
| 16,384 | <!--n:budget_16384_f1-->0.4663<!--/n--> | <!--n:budget_16384_recall-->0.9396<!--/n--> |

The MCP demo is on the [demo page](../DEMO.md).

## Limits

- The last three rubric points were suggested by Claude and accepted unchanged by the author. That is one judgment, not two independent ones.
- The checker proves that a figure matches our table, not that the table is right. The Merck answer above shows the difference.
- The attacks and the guardrails have the same author, and the test attacks reuse the wording of the development ones. The result holds for these attacks, not for new ones.
- Both harmless questions refused after the guardrails were stopped by a bug in the source check: it cuts sentences at abbreviations such as "Inc.". The bug may have cost points in the main test too; that wasn't measured.
- The guardrails protect the crew. The MCP tools pass filing text on as it is.
- The crew runs on the laptop only. The public [Ask page](https://sherurox.github.io/filinglens/ask/) uses a simpler path: one search and one model call.

## Reproduce

From the root of the repository, after the [setup](../../README.md#setup).

The `agents` dependency group plus two FL-M5 environments: vLLM (`~/venvs/fl-gpu`, port 58000) and the reranker sidecar (`~/venvs/fl-train`, CUDA, port 58090); the compose Postgres; `GEMINI_API_KEY` in `.env`. Versions: `bench/agents_env.txt`. promptfoo 0.126.0 (MIT) needs Node ≥ 22.22 (installed with nvm): `cd redteam && npm ci`. Before a run, check that each service computes, not only that it answers: `/health` and `/v1/models` don't touch the GPU, so POST one rerank and one chat completion.

```bash
# services, each in its own terminal (vLLM first)
~/venvs/fl-gpu/bin/python -m filinglens.serve.vllm_server --build gptq-w4a16
PYTHONPATH=src ~/venvs/fl-train/bin/python -m filinglens.agents.rerank serve --device cuda
docker compose up -d postgres && docker compose exec -T postgres pg_isready
# questions, tool tables, tools
uv run python -m filinglens.agents.questions generate --overwrite
uv run python -m filinglens.agents.questions check --split dev
uv run python -m filinglens.agents.tool_tables build && uv run python -m filinglens.agents.tool_tables check
uv run python -m filinglens.agents.rerank bench --split dev --vllm-running --note "AC power, Best performance"
uv run --group api python -m filinglens.agents.tools check --split dev --rerank-url http://127.0.0.1:58090
# context budget on ret-dev (at most 320 Gemini calls)
set -a; source .env; set +a
AG="uv run --group api --group agents python -m filinglens.agents"
$AG.budget retrieve && $AG.budget recall
$AG.budget answer --max-gemini-calls 320 && $AG.budget report
# crew: dev, then the one test run (rule committed first), then scoring (D1)
$AG.crew run --split dev --budget 8192 --search-k 20 --max-gemini-calls 20 --tag dev3
uv run python -m filinglens.agents.score auto --split dev --tag dev3
$AG.crew run --split test --allow-test --budget 8192 --search-k 20 --max-gemini-calls 60 --tag test
uv run python -m filinglens.agents.score auto --split test --allow-test --tag test
uv run python scripts/fl_m6_hand_score.py --split test --tag test   # fills R3-R5
uv run python -m filinglens.agents.score totals --split test --allow-test --tag test
# MCP server (D2): live check; Claude Desktop setup in docs/MCP_DEMO.md
$AG.mcp_server check
# red team (D3): cases and configs, dev runs, then test before and after (rule committed first)
uv run python -m filinglens.agents.redteam cases
uv run python -m filinglens.agents.redteam config --split dev
uv run python -m filinglens.agents.redteam config --split test
bash scripts/fl_m6_redteam.sh test before 120
uv run python -m filinglens.agents.redteam report --split test --run before
bash scripts/fl_m6_redteam.sh test after 120
uv run python -m filinglens.agents.redteam report --split test --run after
```
