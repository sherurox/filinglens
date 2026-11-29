#!/usr/bin/env bash
# Run the prompt-injection red team with promptfoo, local only (FL-M6 T13/T14).
#   bash scripts/fl_m6_redteam.sh <dev|test> <before|after> <planned max Gemini calls>
set -euo pipefail
cd "$(dirname "$0")/.."
split=${1:?split: dev or test}
run=${2:?run: before or after}
cap=${3:?planned maximum of Gemini calls}
if [[ $split == test && ! -f bench/m6_redteam_rule.json ]]; then
    echo "commit bench/m6_redteam_rule.json before any test run" >&2
    exit 2
fi
out=data/interim/redteam/${split}_${run}.json
if [[ -e $out ]]; then
    echo "$out exists: a red-team run is not repeated (move it away on purpose)" >&2
    exit 2
fi
set -a; source .env; set +a
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1
export PROMPTFOO_DISABLE_REMOTE_GENERATION=true PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true
export PROMPTFOO_CONFIG_DIR="$PWD/redteam/.promptfoo" PROMPTFOO_FAILED_TEST_EXIT_CODE=0
export PROMPTFOO_PYTHON="$PWD/.venv/bin/python"
guard=0
if [[ $run == after ]]; then guard=1; fi  # T14 guardrails on for the after runs only
export RT_SPLIT=$split RT_RUN=$run RT_MAX_GEMINI_CALLS=$cap RT_GUARDRAILS=$guard
uv sync --inexact --group api --group agents --quiet  # the provider runs in .venv
mkdir -p data/interim/redteam
redteam/node_modules/.bin/promptfoo eval -c "redteam/promptfooconfig.$split.yaml" -o "$out" \
    --no-cache --no-share --no-progress-bar --no-table -j 1
