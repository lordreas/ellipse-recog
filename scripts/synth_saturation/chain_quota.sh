#!/usr/bin/env bash
# Quota of the lookup table (docs/synth_saturation.md, "Quota of the lookup table"): the ablation of the design value 256
# entries per sub-cell with 512 and 128 (engine read cap cell_cap = quota). Resumable. World from SYNTH_WORLD.
#   scripts/synth_saturation/chain_quota.sh qcheck                       check 2 for quota 512 (plane world, R 42)
#   SYNTH_WORLD=h1 SYNTH_QUOTA=512 scripts/synth_saturation/chain_quota.sh qbuild qruns qreport
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain_quota.sh timing       run time of every map, quotas 128, 256, 512
#   scripts/synth_saturation/chain_quota.sh figs                         figures of the ablation (all worlds)
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1
export SYNTH_WORLD=${SYNTH_WORLD:-plane}
MEM=/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh
GPU="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared"
PY="env -u PYTHONPATH uv run python"
S=scripts/synth_saturation
RS="9 13 19 28 42 61 90 132 194 285 418 613 900"
SIGMAS=$(python3 -c "print(','.join(f'{0.05 * i:.2f}' for i in range(21)))")
OUTW=/home/leonard/git/ellipse-recog/data/work/demos/synth_saturation
[ "$SYNTH_WORLD" = plane ] || OUTW=$OUTW/$SYNTH_WORLD
PRE=""
[ "$SYNTH_WORLD" = plane ] || PRE="${SYNTH_WORLD}_"

py()  { $MEM 10 $PY "$@"; }
gpu() { $GPU $MEM 10 $PY "$@"; }
built() { [ -f "$OUTW/maps/synth_${PRE}s$(printf %03d "$1")/build.json" ]; }

run_auto() {                      # one map: table form and lock from run.py plan (tables of SYNTH_QUOTA); pieces
  local R=$1 lock form host gmem
  read -r lock form host gmem < <(py $S/run.py plan --R "$R")
  echo "run R $R quota ${SYNTH_QUOTA:-256}: lock $lock, form $form, host $host GB, GPU $gmem GB"
  for _ in 1 2 3 4 5 6; do
    if [ "$lock" = shared ]; then
      gpu $S/run.py map --R "$R" --sigmas "$SIGMAS" --control --tag main --form "$form" --stop-min 25
    else
      $S/big.sh "$host" "$gmem" $PY $S/run.py map --R "$R" --sigmas "$SIGMAS" --control --tag main --form "$form" \
        --stop-min 55
    fi
  done
}

stage_qcheck() {                  # quota 512: the streamed table and answers against the stock path with cell_cap 512
  export SYNTH_WORLD=plane SYNTH_QUOTA=512
  gpu $S/gbuild.py qtable --R 42
  gpu $S/run.py map --R 42 --sigmas 0,0.1,0.3 --control --tag check
  gpu $S/run.py map --R 42 --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
  py $S/checks.py identity --R 42 --tag check
}

stage_qbuild() {
  for R in $RS; do if built "$R"; then gpu $S/gbuild.py qtable --R "$R"; fi; done
}

stage_qruns() {
  for R in $RS; do if built "$R"; then run_auto "$R"; fi; done
}

stage_qreport() {
  py $S/evaluate.py --tag main --figs
  py $S/recount.py --world "$SYNTH_WORLD" --quota "$SYNTH_QUOTA"
}

stage_timing() {                  # exclusive holds of at most 10 minutes: one per map below R 613, one per quota above
  local R form host gmem q
  for R in $RS; do
    if ! built "$R"; then continue; fi
    read -r form host gmem < <(py $S/timing.py plan --R "$R")
    if [ "$R" -lt 613 ]; then
      $S/big.sh "$host" "$gmem" $PY $S/timing.py run --R "$R" --quotas 128,256,512 --form "$form"
    else
      for q in 256 512 128; do
        $S/big.sh "$host" "$gmem" $PY $S/timing.py run --R "$R" --quotas $q --form "$form"
      done
    fi
  done
}

stage_figs() {
  py $S/evaluate.py --quota-figs
}

stages=("$@")
for st in "${stages[@]}"; do
  echo "=== stage $st ($SYNTH_WORLD, quota ${SYNTH_QUOTA:-256}) $(date '+%F %T')"
  "stage_$st"
done
echo "=== done $(date '+%F %T')"
