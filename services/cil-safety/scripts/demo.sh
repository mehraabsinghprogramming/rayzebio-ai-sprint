#!/usr/bin/env bash
# Demo walkthrough for the 30 Nov presentation. Requires a running service and jq.
#   BASE=http://localhost:8001 ./services/cil-safety/scripts/demo.sh
set -euo pipefail

BASE="${BASE:-http://localhost:8000}"
API="$BASE/api/v1/ai/cil-safety"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$HERE/../../.venv/bin/python}"
SUBJ="RZ-SIM-001-SITE01-0001"
RUN=$(date +%s)  # unique AE sequence ids so the demo can be re-run

tok() { (cd "$HERE" && "$PY" scripts/make_dev_token.py "$1" --user "demo-$1"); }
PHYS=$(tok SAFETY_PHYSICIAN)
CLINOPS=$(tok CLINOPS)
DM=$(tok DATA_MANAGER)
hdr() { echo "Authorization: Bearer $1"; }
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

step "1. Health"
curl -s "$API/health" | jq '.data | {status, ml: .ml.model_version, rows: .database.row_counts}'

step "2. Misspelled + abbreviated + ambiguous AEs"
CODED=$(curl -s -X POST "$API/ae/code" -H "$(hdr "$PHYS")" -H 'Content-Type: application/json' -d "{\"items\":[
  {\"verbatim\":\"thrombocytopaenia\",\"ae_seq\":\"DEMO-$RUN-1\",\"usubjid\":\"$SUBJ\"},
  {\"verbatim\":\"low plts\",\"ae_seq\":\"DEMO-$RUN-2\",\"usubjid\":\"$SUBJ\"},
  {\"verbatim\":\"N/V\",\"ae_seq\":\"DEMO-$RUN-3\",\"usubjid\":\"$SUBJ\"}]}")
echo "$CODED" | jq '.data.results[] | {verbatim, top_1_term_id, top_1_confidence, review_status, review_queue_id}'
QID=$(echo "$CODED" | jq -r '.data.results[2].review_queue_id')

step "3. Mixed-unit lab grading (/µL and g/L)"
curl -s -X POST "$API/labs/grade" -H "$(hdr "$PHYS")" -H 'Content-Type: application/json' -d '{"items":[
  {"analyte":"PLATELETS","original_value":45000,"original_unit":"/µL","lln":150000},
  {"analyte":"HAEMOGLOBIN","original_value":75,"original_unit":"g/L","lln":120}]}' \
  | jq '.data.results[] | {analyte, original_value, original_unit, value_norm, unit_norm, grade, grade_rationale}'

step "4. Potential missing AEs (reconciliation gaps)"
curl -s "$API/data-quality/flags?flag_type=RECONCILIATION_GAP&page_size=3" -H "$(hdr "$DM")" \
  | jq '{total: .data.total, first: .data.items[0] | {usubjid, entity_id, message}}'
GAP_SUBJ=$(curl -s "$API/data-quality/flags?flag_type=RECONCILIATION_GAP&page_size=1" -H "$(hdr "$DM")" | jq -r '.data.items[0].usubjid')

step "5. Timeline for a subject with a gap"
curl -s "$API/subjects/$GAP_SUBJ/timeline" -H "$(hdr "$PHYS")" \
  | jq '.data | {usubjid, first_dose_date, counts, potential_gaps, gap_events: [.events[] | select(.reconciliation.status=="UNRECONCILED_GAP") | {date, study_day, test, grade}]}'

step "6. Physician overrides the ambiguous AE (audited)"
curl -s -X POST "$API/review-queue/$QID/override" -H "$(hdr "$PHYS")" -H 'Content-Type: application/json' \
  -d '{"term_id":"CIL-GI-001","reason":"Investigator confirmed nausea without vomiting"}' | jq '.data.item | {id, status, final_code}'
curl -s "$API/audit-log?action=AE_CODE_OVERRIDDEN&page_size=1" -H "$(hdr "$PHYS")" | jq '.data.items[0] | {ts_utc, actor, action, old_value, new_value, reason}'

step "7. Forbidden role + missing token"
curl -s "$API/subjects/$SUBJ/timeline" -H "$(hdr "$CLINOPS")" | jq '{status: "403", error}'
curl -s "$API/summary/ae-by-grade" | jq '{status: "401", error}'
curl -s "$API/summary/ae-by-grade" -H "$(hdr "$CLINOPS")" | jq '.data | {view, items: .items[:2]}'
