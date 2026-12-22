#!/usr/bin/env bash
# Does the secret scan still catch secrets? (FL-M10 T1)
#   bash scripts/gitleaks_selftest.sh <path to gitleaks>
# Plants made-up values in a throwaway repository and scans it with this project's config: three
# must be found, and one (a file checksum in an allowed place) must not. The values are computed
# here, so no key-like string is committed.
set -euo pipefail

gitleaks=$(realpath "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

hash=$(printf 'filinglens self-test' | sha256sum | cut -d' ' -f1)
mkdir -p "$tmp/src" "$tmp/bench" "$tmp/docs/dbt"
printf 'api_key = "%s"\n' "$hash" > "$tmp/src/settings.py"                # allowed shape, wrong file
printf '{"api_key": "%s"}\n' "${hash:0:40}" > "$tmp/bench/merge.json"     # allowed file, wrong shape
printf 'token: ghp_%s\n' "${hash:0:36}" > "$tmp/docs/dbt/index.html"      # allowed file, other rule
printf '{"tokenizer.json": "%s"}\n' "$hash" > "$tmp/bench/quant_x.json"   # allowed

cp "$root/.gitleaks.toml" "$tmp/"
git -C "$tmp" init -q
git -C "$tmp" add -A
git -C "$tmp" -c user.name=selftest -c user.email=selftest@example.invalid \
  -c commit.gpgsign=false commit -qm selftest

code=0
"$gitleaks" git --no-banner --redact --log-level error \
  --report-format json --report-path "$tmp/report.json" "$tmp" || code=$?
found=$(jq -r '.[].File' "$tmp/report.json" | sort -u | paste -sd' ')
expected="bench/merge.json docs/dbt/index.html src/settings.py"
if [[ $code -ne 1 || $found != "$expected" ]]; then
  echo "self-test: FAIL (exit $code)"
  echo "  expected: $expected"
  echo "  found:    $found"
  exit 1
fi
echo "self-test: OK (3 planted secrets found, the checksum allowed)"
