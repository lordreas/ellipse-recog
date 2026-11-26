#!/usr/bin/env bash
# Decision without images on the list variants of sc_global.py at 2,460 km2 (agent "scaling", docs/sat_scaling.md;
# TUNE PART ONLY; CPU). Per variant: the second check of the best 300 hypotheses of the list and of its not-in-map
# control (g2_check.py, check2.DEFAULTS), the re-scored lists (g2_eval.py --write-list lsd) and the decision
# (ni_decide.py: rule of one view with the half-split tail thresholds of the variant's own statistics, two views,
# union), exactly the chain of docs/sat_noimg_report.md section 7.
#   bash scripts/aerial/sc_decide.sh global16384 global8192 global4096
#   bash scripts/aerial/sc_decide.sh refcheck        # the chain on the stored lists (must give 139 / 177)
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python"
R=$WORK_ROOT/demos/aerial/results
for V in "$@"; do
  if [ "$V" = refcheck ]; then
    $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-tk2460-t12-s0-rts.npz --strip 0 \
      --source pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz --thr-halves tk2460-t12-s0-rts --tag sc-refcheck
    continue
  fi
  for c in "" "-nim"; do                      # the control's name as sq_eval.nim_name expects it
    [ -f "$R/sc-hyp1000-$V-P100$c.npz" ] || mv "$R/sc-hyp1000-$V$c-P100.npz" "$R/sc-hyp1000-$V-P100$c.npz"
  done
  $M scripts/aerial/g2_check.py --list "sc-hyp1000-$V-P100" --strip 0 --N 300 --name "sc-$V-s0-rts" --workers 5 \
    2>&1 | grep -v '^query '
  $M scripts/aerial/g2_check.py --list "sc-hyp1000-$V-P100-nim" --strip 0 --N 300 --name "sc-$V-s0-nim-rts" \
    --workers 5 2>&1 | grep -v '^query '
  $M scripts/aerial/g2_eval.py --name "sc-$V-s0-rts" --scores lsd --N 300 --rules tail --write-list lsd
  $M scripts/aerial/ni_decide.py decide --list "pc-hyp1000-g2-sc-$V-s0-rts.npz" --strip 0 \
    --source "sc-hyp1000-$V-P100.npz" --thr-halves "sc-$V-s0-rts" --tag "sc-$V"
done
