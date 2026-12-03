#!/usr/bin/env bash
# FL-M7 eval environment -> bench/eval_env.txt (T7, decision M7-2).
# Every package the `eval` group resolves to (direct and transitive) is listed with the license its
# own metadata declares; plus the judge model (Hugging Face cache, pinned revision, card license)
# and the vLLM / PyTorch versions of the venv that serves it.
# Usage (repo root): bash scripts/fl_m7_eval_env.sh
set -uo pipefail  # no -e: a missing piece must not stop the record

OUT=bench/eval_env.txt
JUDGE=Qwen/Qwen3-4B-AWQ@74d4bd2bd4bff9cafc9345221320bffb08b406a3
GPU_PY=~/venvs/fl-gpu/bin/python

{
  echo "# FL-M7 eval environment (RAGAS judge)"
  echo "recorded_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "command: bash scripts/fl_m7_eval_env.sh"
  dirty=$(git status --porcelain | awk '{print $2}' | grep -v '^bench/' | tr '\n' ' ')
  echo "git: $(git rev-parse --short HEAD); uncommitted outside bench/: ${dirty:-none}"
  echo "uv: $(uv --version 2>&1)"

  echo; echo "## eval group: direct dependencies (pyproject.toml)"
  sed -n '/^eval = \[/,/^\]/p' pyproject.toml

  echo; echo "## eval group: every resolved package, version and declared license"
  mapfile -t names < <(
    uv export --only-group eval --no-emit-project --no-hashes --no-header \
      --format requirements-txt 2>/dev/null |
      grep -E '^[A-Za-z0-9]' | sed -E 's/[^A-Za-z0-9._-].*//' | sort -u
  )
  if ((${#names[@]})); then
    uv run --quiet --group eval python scripts/env_info.py packages "${names[@]}"
  else
    echo "(uv export found no eval group)"
  fi

  echo; echo "## judge model (local Hugging Face cache)"
  uv run --quiet python scripts/env_info.py models "$JUDGE"

  echo; echo "## judge server venv (~/venvs/fl-gpu)"
  if [[ -x $GPU_PY ]]; then
    "$GPU_PY" scripts/env_info.py packages vllm torch transformers
  else
    echo "fl-gpu venv: not found"
  fi
} > "$OUT" 2>&1

cat "$OUT"
