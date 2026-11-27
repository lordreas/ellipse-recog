#!/usr/bin/env bash
# Round 2, after the technical fault (empty sea pieces of the HKisland map; the fixed box in pc_eval): the HKisland
# engine runs resume (finished pieces are kept), then every chain runs again.
set -uo pipefail
cd "$(dirname "$0")/../.."
R="bash scripts/aerial/dv_runs.sh"
L=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial_dev/logs
log() { echo "$(date '+%F %T') $*" >> "$L/round2.log"; }
( $R chain VPAIR-even; log "chain VPAIR-even done (re-run)" ) &
for S in HKisland01 HKisland_GNSS01; do
  $R engine "$S"; log "engine $S done (resumed)"
  ( $R chain "$S"; log "chain $S done (re-run)" ) &
done
wait
log "round 2 re-run done"
