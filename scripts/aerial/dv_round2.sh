#!/usr/bin/env bash
# Round 2 of the development flights (docs/aerial_dev.md section 11), in order. Logs: data/work/demos/aerial_dev/logs.
#   bash scripts/aerial/dv_round2.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
R="bash scripts/aerial/dv_runs.sh"
L=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial_dev/logs
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python"
log() { echo "$(date '+%F %T') $*" >> "$L/round2.log"; }
FL="HKisland01 HKisland_GNSS01 VPAIR-even"
# checks of the changed code on AMtown01 tune (engine: GPU; chain: processor) and the front-ends, in parallel
( $R idengine > /dev/null 2>&1; log "idengine: $(grep RESULT "$L/idengine_check.log")" ) &
( $M scripts/aerial/dv_chain.py all --seq AMtown01-tune --tag ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512 \
    --run dvchk-tune-t12 > "$L/idcheck_chain2.log" 2>&1
  env -u PYTHONPATH uv run python scripts/aerial/dv_idcheck.py > "$L/idcheck_chain2_compare.log" 2>&1
  log "chain idcheck: $(grep RESULT "$L/idcheck_chain2_compare.log")" ) &
( $R lrdb hkisland 11000; log "lrdb hkisland done"; $R lrdb vpair; log "lrdb vpair done" ) &
for S in $FL; do $R frontend "$S"; log "frontend $S: $(tail -1 "$L/frontend_$S.log")"; done
for S in HKisland01 HKisland_GNSS01; do $R offset "$S"; log "offset $S done"; done
wait
# engine runs (3 processes each), chains behind them, baselines two at a time
( $R lr HKisland01; log "lr HKisland01 done"; $R lr VPAIR-even; log "lr VPAIR-even done" ) &
( $R lr HKisland_GNSS01; log "lr HKisland_GNSS01 done" ) &
for S in $FL; do $R engine "$S"; log "engine $S done"; ( $R chain "$S"; log "chain $S done" ) & done
wait
log "round 2 runs done"
