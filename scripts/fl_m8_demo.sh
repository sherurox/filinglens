#!/usr/bin/env bash
# FL-M8 T2/T3: the recorded walk-through of the FL-M5 Cloud Run API (spec M8.1).
#
#   bash scripts/fl_m8_demo.sh --no-answer   # rehearsal: /health /companies /search /costs, 0 Gemini calls
#   bash scripts/fl_m8_demo.sh               # recording: the same plus one /answer (one Gemini call)
#   options: --no-pause (no Enter between steps), --no-warm (skip the untimed warm-up)
#
# Gemini budget for FL-M8: at most 3 /answer calls in total, counted in $FL_DEMO_COUNTER. The
# counter goes up BEFORE the call, so a failed call (502, 429, timeout) still counts; at 3 the
# script refuses before sending anything. Every response body is saved in a run folder
# (data/interim/demo/run-<UTC time>/), so the numbers in docs/CLOUD_RUN_DEMO.md come from files,
# not from the video. Needs curl and jq.
set -euo pipefail

URL=${URL:-https://filinglens-api-557912440708.us-east1.run.app}
COUNTER=${FL_DEMO_COUNTER:-data/interim/demo/answer_calls.txt}
MAX_ANSWERS=3
TICKER=AEP
QUESTION="What affects the ability to build generation capacity?"
USER_LABEL=demo-video

answer=1 pause=1 warm=1
for arg in "$@"; do
  case "$arg" in
    --no-answer) answer=0 ;;
    --no-pause) pause=0 ;;
    --no-warm) warm=0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
command -v jq >/dev/null || { echo "jq is required (sudo apt-get install -y jq)" >&2; exit 2; }

used=$(cat "$COUNTER" 2>/dev/null || echo 0)
if [[ $answer == 1 && $used -ge $MAX_ANSWERS ]]; then
  echo "refusing: $used of $MAX_ANSWERS /answer calls already used ($COUNTER); use --no-answer" >&2
  exit 3
fi

RUN_DIR=data/interim/demo/run-$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir -p "$RUN_DIR" "$(dirname "$COUNTER")"
CODE="" SECS="" BODY=""

req() { # req <name> GET <path> | req <name> POST <path> <json> [header]
  local name=$1 method=$2 path=$3 meta
  local args=(-sS --max-time 130 -o "$RUN_DIR/$name.json" -w '%{http_code} %{time_total}')
  if [[ $method == POST ]]; then
    args+=(-X POST -H 'content-type: application/json' -d "$4")
    [[ -n ${5:-} ]] && args+=(-H "$5")
  fi
  meta=$(curl "${args[@]}" "$URL$path")
  CODE=${meta% *} SECS=${meta#* }
  BODY=$(cat "$RUN_DIR/$name.json")
  printf '%s %s %s %s\n' "$name" "$CODE" "$SECS" "$(date -u +%H:%M:%SZ)" >>"$RUN_DIR/calls.txt"
}
ok_or_stop() { # anything but HTTP 200 with a JSON body stops the walk-through, raw body shown
  if [[ $CODE != 200 ]] || ! jq -e . >/dev/null 2>&1 <<<"$BODY"; then
    printf '\nHTTP %s in %.2f s, body (first 400 bytes):\n%s\n' "$CODE" "$SECS" "${BODY:0:400}"
    echo "stopped: see $RUN_DIR (a 500 on /health usually means a stale database connection:" \
      "let the instance scale to zero, ~15 min idle, and start again)" >&2
    exit 1
  fi
}
show() { printf '\n\033[1m== %s\033[0m\n$ %s\n\n' "$1" "$2"; }
status() { printf '\n(HTTP %s in %.2f s)\n' "$CODE" "$SECS"; }
next() { if [[ $pause == 1 ]]; then read -r -p $'\n[Enter] ' _; fi; }

if [[ $warm == 1 ]]; then # untimed: wakes the instance (cold start ~10 s) before recording
  echo "warm-up: GET /health ..."
  req warmup GET /health
  printf 'warm-up: HTTP %s in %.2f s\n' "$CODE" "$SECS"
  ok_or_stop
  [[ $pause == 1 ]] && read -r -p $'\nStart the screen recording, then press Enter ' _
fi

clear 2>/dev/null || true
echo "FilingLens API on Cloud Run (FL-M5), $(date -u '+%Y-%m-%d %H:%M UTC')"
echo "$URL"
echo "Google Cloud trial + Neon free + Gemini free tier; actual spend \$0"
next

show "GET /health" "curl -s \$URL/health"
req health GET /health
ok_or_stop
jq . <<<"$BODY"
status
next

show "GET /companies: the demo database" "curl -s \$URL/companies"
req companies GET /companies
ok_or_stop
jq -r '"\(.count) companies", "",
  (.companies | group_by(.sector)[] | "\(.[0].sector): \(map(.ticker) | join(" "))")' \
  <<<"$BODY" | fold -s -w 110
status
next

SEARCH=$(jq -cn --arg t "$TICKER" --arg q "$QUESTION" '{ticker: $t, question: $q, k: 3}')
show "POST /search: int8 bge-base query vector, exact search within one company" \
  "curl -s -X POST \$URL/search -d '$SEARCH'"
req search POST /search "$SEARCH"
ok_or_stop
jq -r '.hits | to_entries[] | "[\(.key + 1)] score \(.value.score)  FY\(.value.fiscal_year)  \(.value.heading // "")",
  "    \(.value.text[:260] | gsub("\\s+"; " "))…", "    \(.value.filing_url)", ""' <<<"$BODY"
status
next

if [[ $answer == 1 ]]; then
  echo $((used + 1)) >"$COUNTER" # counted before the call
  ASK=$(jq -cn --arg t "$TICKER" --arg q "$QUESTION" '{ticker: $t, question: $q}')
  show "POST /answer: Gemini (free tier) answers from the top 5 excerpts, with citations" \
    "curl -s -X POST \$URL/answer -H 'X-User: $USER_LABEL' -d '$ASK'"
  req answer POST /answer "$ASK" "X-User: $USER_LABEL"
  if [[ $CODE == 200 ]]; then
    jq -r '.answer' <<<"$BODY" | fold -s -w 110
    echo
    jq -r '.citations[] | "[\(.n)] FY\(.fiscal_year)  \(.filing_url)"' <<<"$BODY"
    echo
    jq -r '"model \(.model), Gemini latency \(.latency_s) s, tokens \(.tokens.prompt) in / \(.tokens.output) out",
      "list price $\(.cost.list_price_usd) (\(.cost.basis)); actual spend $\(.cost.actual_spend_usd)"' \
      <<<"$BODY"
  else
    echo "Gemini call failed; the API returns the error and the search hits:"
    jq -r '.detail.error? // .detail? // .' 2>/dev/null <<<"$BODY" | head -5 || true
    jq -e . >/dev/null 2>&1 <<<"$BODY" || echo "${BODY:0:400}"
  fi
  status
  echo "(/answer calls used for FL-M8: $((used + 1)) of $MAX_ANSWERS)"
  next
fi

show "GET /costs: every model call metered in Postgres (last 30 days)" "curl -s \$URL/costs"
req costs GET /costs
ok_or_stop
{
  echo -e "route\tbackend\trequests\tprompt_tok\toutput_tok\tp95_s\tlist_usd\terrors"
  jq -r '.by_route_backend[] | [.route, .backend, .requests, .prompt_tokens, .output_tokens,
    (.latency_p95_s * 1000 | round / 1000), (.cost_usd * 1e6 | round / 1e6), .errors] | @tsv' <<<"$BODY"
} | awk -F'\t' '{ printf "%-8s %-26s %8s %11s %11s %8s %11s %6s\n", $1, $2, $3, $4, $5, $6, $7, $8 }'
jq -r '"\nlist-price total $\(.list_price_usd_total * 1e6 | round / 1e6) (rounded for display); actual spend $\(.actual_spend_usd)"' <<<"$BODY"
status

echo
echo "responses saved in $RUN_DIR"
bad=$(awk '$2 != 200' "$RUN_DIR/calls.txt" | wc -l)
exit $((bad > 0))
