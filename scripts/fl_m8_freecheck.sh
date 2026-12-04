#!/usr/bin/env bash
# FL-M8 T2: $0 check before the Cloud Run demo recording (spec M8.1). Read-only: it changes nothing.
#
#   set -a; source .env; set +a      # GCP_PROJECT, GCP_REGION, GCP_BILLING
#   TRIAL_CREDIT_LEFT=<USD> TRIAL_DAYS_LEFT=<n> NET_COST=<USD> \
#     bash scripts/fl_m8_freecheck.sh | tee bench/m8_cloudrun_freecheck.txt
#
# The three variables are read by hand in the console (no API exposes them):
#   TRIAL_CREDIT_LEFT, TRIAL_DAYS_LEFT  Billing -> Overview -> "Free trial credit" card
#   NET_COST  Billing -> Reports, project filinglens-run-261127, this month, "Total cost"
#             (cost after credits; the trial credit covers usage, so it must be 0.00)
# Exits 1 if any check fails. The billing account ID is masked (the output is committed).
set -uo pipefail

: "${GCP_PROJECT:?source .env first}" "${GCP_REGION:?}" "${GCP_BILLING:?}"
: "${TRIAL_CREDIT_LEFT:?read it in the console}" "${TRIAL_DAYS_LEFT:?}" "${NET_COST:?}"
SERVICE=filinglens-api
BUDGET_NAME="filinglens-run 5 USD"
FREE_AR_BYTES=500000000 # Artifact Registry free storage: 0.5 GB (decimal, the stricter reading)
FREE_SECRET_VERSIONS=6
fails=0

check() { # check <ok?> <label> <value>
  local mark=PASS
  if [[ "$1" != 1 ]]; then mark=FAIL; fails=$((fails + 1)); fi
  printf '%-5s %-44s %s\n' "$mark" "$2" "$3"
}
mask() { printf '%s' "${1:0:4}…${1: -4}"; }

echo "FL-M8 C1 free check, $(date -u +%Y-%m-%dT%H:%M:%SZ), project $GCP_PROJECT, region $GCP_REGION"
echo "$(gcloud version 2>/dev/null | head -1)"
echo

# 1. The project's billing is the trial account, and that account is open.
proj=$(gcloud billing projects describe "$GCP_PROJECT" --format=json)
acct=$(jq -r '.billingAccountName // "" | sub("billingAccounts/"; "")' <<<"$proj")
check "$([[ $(jq -r .billingEnabled <<<"$proj") == true ]] && echo 1)" \
  "billing enabled on the project" "$(jq -r .billingEnabled <<<"$proj")"
check "$([[ "$acct" == "$GCP_BILLING" ]] && echo 1)" \
  "linked account = GCP_BILLING (trial account)" "$(mask "$acct")"
open=$(gcloud billing accounts describe "$GCP_BILLING" --format='value(open)')
check "$([[ "$open" == True ]] && echo 1)" "trial billing account open" "$open"

# 2. Hand-read console values: trial still running, nothing owed after credits.
check "$([[ "$TRIAL_DAYS_LEFT" =~ ^[0-9]+$ && "$TRIAL_DAYS_LEFT" -gt 0 ]] && echo 1)" \
  "trial days left (console, by hand)" "$TRIAL_DAYS_LEFT"
check "$([[ "$TRIAL_CREDIT_LEFT" =~ ^[0-9.]+$ ]] && echo 1)" \
  "trial credit left, USD (console, by hand)" "$TRIAL_CREDIT_LEFT"
check "$([[ "$NET_COST" =~ ^[0-9.]+$ ]] && awk -v c="$NET_COST" 'BEGIN { print (c + 0 == 0) ? 1 : 0 }')" \
  "cost after credits this month, USD (by hand)" "$NET_COST"

# 3. The service can't scale past one instance and doesn't idle.
svc=$(gcloud run services describe "$SERVICE" --region="$GCP_REGION" --format=json)
ann='.spec.template.metadata.annotations'
max=$(jq -r "$ann[\"autoscaling.knative.dev/maxScale\"] // \"unset\"" <<<"$svc")
min=$(jq -r "$ann[\"autoscaling.knative.dev/minScale\"] // \"0\"" <<<"$svc")
check "$([[ "$max" == 1 ]] && echo 1)" "Cloud Run max instances" "$max"
check "$([[ "$min" == 0 ]] && echo 1)" "Cloud Run min instances" "$min"
echo "      url $(jq -r .status.url <<<"$svc")"
echo "      revision $(jq -r .status.latestReadyRevisionName <<<"$svc")"
echo "      image $(jq -r '.spec.template.spec.containers[0].image' <<<"$svc")"

# 4. The budget alert exists (it alerts; it doesn't cap).
budgets=$(gcloud billing budgets list --billing-account="$GCP_BILLING" --format=json)
budget=$(jq -c --arg n "$BUDGET_NAME" '[.[] | select(.displayName == $n)] | first // empty' \
  <<<"$budgets")
found=$([[ -n "$budget" ]] && echo 1)
[[ -n "$budget" ]] || budget='{}'
check "$found" "budget alert \"$BUDGET_NAME\"" \
  "$(jq -r '"\(.amount.specifiedAmount.units // "?") \(.amount.specifiedAmount.currencyCode // "")"
    + ", thresholds " + ([.thresholdRules[]?.thresholdPercent] | map(tostring) | join(" "))' \
    <<<"$budget")"

# 5. Storage inside the always-free amounts.
# Recent gcloud has no sizeBytes field and prints "Repository Size: <n>MB" instead; an unreadable
# size FAILS (a missing value must never pass as 0).
ar_err=$(mktemp)
ar_out=$(gcloud artifacts repositories describe filinglens --location="$GCP_REGION" --format=json \
  2>"$ar_err") || true
ar=$(jq -r '.sizeBytes // empty' <<<"$ar_out" 2>/dev/null) ar_src="sizeBytes"
if [[ -z "$ar" ]]; then
  mb=$(cat - "$ar_err" <<<"$ar_out" | sed -nE 's/.*Repository Size: *([0-9.]+) *MB.*/\1/p' | head -1)
  if [[ -n "$mb" ]]; then
    ar=$(awk -v m="$mb" 'BEGIN { printf "%d", m * 1000000 }') ar_src="\"Repository Size: ${mb}MB\""
  fi
fi
rm -f "$ar_err"
check "$([[ "$ar" =~ ^[0-9]+$ && "$ar" -gt 0 && "$ar" -le $FREE_AR_BYTES ]] && echo 1)" \
  "Artifact Registry bytes (free 0.5 GB)" "${ar:-unreadable} (from ${ar_src})"
versions=0
for s in $(gcloud secrets list --format='value(name)'); do
  n=$(gcloud secrets versions list "$s" --filter='state=ENABLED' --format='value(name)' | wc -l)
  versions=$((versions + n))
done
check "$([[ $versions -le $FREE_SECRET_VERSIONS ]] && echo 1)" \
  "active secret versions (free 6)" "$versions"

echo
echo "Teardown (README \"Resources and teardown\"):"
echo "  gcloud projects delete $GCP_PROJECT"
echo "  gcloud billing budgets list --billing-account=\"\$GCP_BILLING\""
echo "  gcloud billing budgets delete <budget-id> --billing-account=\"\$GCP_BILLING\""
echo "  gh release delete fl-m5-cloudrun-demo --cleanup-tag --yes   # after T3 creates it"
echo
if [[ $fails -eq 0 ]]; then echo "RESULT: all checks pass"; else echo "RESULT: $fails check(s) FAIL"; fi
exit $((fails > 0))
