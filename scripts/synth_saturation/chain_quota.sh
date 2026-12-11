#!/usr/bin/env bash
# Quota of the lookup table (docs/synth_saturation.md, "Quota of the lookup table"): the ablation of the design value 256
# entries per sub-cell with 512 and 128 (engine read cap cell_cap = quota). Resumable; a failing step ends the chain.
# World from SYNTH_WORLD; the 12 maps R 9 to 613 (R 900 does not load under the 16 GB process limit of the machine).
#   scripts/synth_saturation/chain_quota.sh qcheck                        check 2 for quota 512 (plane world, R 42)
#   SYNTH_WORLD=plane SYNTH_QUOTA=512 scripts/synth_saturation/chain_quota.sh qbuild qruns qreport
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain_quota.sh qmap           worlds with heights, map by map: tables of
#        512 and 128 on the external disk (TDIR, linked next to the engine cache), runs, timing, tables removed
#   SYNTH_WORLD=h1 SYNTH_QUOTA=512 scripts/synth_saturation/chain_quota.sh qreport
#   SYNTH_WORLD=plane scripts/synth_saturation/chain_quota.sh timing      run time of every map, quotas 128, 256, 512
#   scripts/synth_saturation/chain_quota.sh figs                          figures of the ablation (all worlds)
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1
export SYNTH_WORLD=${SYNTH_WORLD:-plane}
MEM=/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh
GPU="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared"
PY="env -u PYTHONPATH uv run python"
S=scripts/synth_saturation
RS="9 13 19 28 42 61 90 132 194 285 418 613"
SIGMAS=$(python3 -c "print(','.join(f'{0.05 * i:.2f}' for i in range(21)))")
OUTW=/home/leonard/git/ellipse-recog/data/work/demos/synth_saturation
[ "$SYNTH_WORLD" = plane ] || OUTW=$OUTW/$SYNTH_WORLD
PRE=""
[ "$SYNTH_WORLD" = plane ] || PRE="${SYNTH_WORLD}_"
TDIR=/media/leonard/T9/ellipse-recog/work/synth_saturation/tables     # ablation tables of the worlds with heights
INT_FLOOR=40                     # GB free on the internal disk
T9_FLOOR=20                      # GB free on the external disk

py()  { $MEM 10 $PY "$@"; }
gpu() { $GPU $MEM 10 $PY "$@"; }
built() { [ -f "$OUTW/maps/synth_${PRE}s$(printf %03d "$1")/build.json" ]; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

disk_ok() {                       # disk_ok PATH NEED_GB FLOOR_GB: stop with a log line when the write would cross the floor
  local f
  f=$(free_gb "$1")
  if [ $((f - $2)) -lt "$3" ]; then
    echo "STOP $(date '+%F %T'): $1 has $f GB free, the step needs up to $2 GB, the floor is $3 GB"
    return 1
  fi
  echo "disk $1: $f GB free, step needs up to $2 GB"
}

table_need() {                    # GB that the table of quota $2 of map $1 needs while it is built (entries x 44 bytes)
  python3 -c "
import json
b = json.load(open('$OUTW/maps/synth_${PRE}s%03d/build.json' % $1))
e = min(b['selected'], 2 * b['table_entries']) if $2 > 256 else b['table_entries']
print(int(e * 44 / 1e9) + 1)"
}

run_auto() {                      # one map: table form and lock from run.py plan (tables of SYNTH_QUOTA); pieces
  local R=$1 lock form host gmem
  read -r lock form host gmem < <(py $S/run.py plan --R "$R")
  echo "run R $R quota ${SYNTH_QUOTA:-256}: lock $lock, form $form, host $host GB, GPU $gmem GB"
  for _ in 1 2 3 4 5 6; do
    if [ "$lock" = shared ]; then
      gpu $S/run.py map --R "$R" --sigmas "$SIGMAS" --control --tag main --form "$form" --stop-min 25
    else
      $S/big.sh "$host" "$gmem" $PY $S/run.py map --R "$R" --sigmas "$SIGMAS" --control --tag main --form "$form" \
        --stop-min 9
    fi
  done
}

time_map() {                      # exclusive holds of at most 10 minutes: all quotas below R 613, one per quota above
  local R=$1 form host gmem q
  read -r form host gmem < <(py $S/timing.py plan --R "$R")
  if [ "$R" -lt 613 ]; then
    $S/big.sh "$host" "$gmem" $PY $S/timing.py run --R "$R" --quotas 128,256,512 --form "$form"
  else
    for q in 256 512 128; do
      $S/big.sh "$host" "$gmem" $PY $S/timing.py run --R "$R" --quotas $q --form "$form"
    done
  fi
}

stage_qcheck() {                  # quota 512: the streamed table and answers against the stock path with cell_cap 512
  export SYNTH_WORLD=plane SYNTH_QUOTA=512
  disk_ok / 1 $INT_FLOOR
  gpu $S/gbuild.py qtable --R 42
  gpu $S/run.py map --R 42 --sigmas 0,0.1,0.3 --control --tag check
  gpu $S/run.py map --R 42 --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
  py $S/checks.py identity --R 42 --tag check
}

stage_qbuild() {                  # plane world: the ablation tables are small (internal disk)
  local R
  for R in $RS; do
    if built "$R"; then
      disk_ok / 1 $INT_FLOOR
      gpu $S/gbuild.py qtable --R "$R"
    fi
  done
}

stage_qruns() {
  local R
  for R in $RS; do if built "$R"; then run_auto "$R"; fi; done
}

stage_qmap() {                    # worlds with heights: map by map (tables of 512 and 128 on the external disk)
  local R q
  mkdir -p "$TDIR"
  for R in $RS; do
    built "$R" || continue
    for q in 512 128; do
      disk_ok /media/leonard/T9 "$(table_need "$R" $q)" $T9_FLOOR
      disk_ok / 1 $INT_FLOOR
      SYNTH_QUOTA=$q SYNTH_TABLE_DIR=$TDIR gpu $S/gbuild.py qtable --R "$R"
    done
    for q in 512 128; do SYNTH_QUOTA=$q run_auto "$R"; done
    time_map "$R"
    rm -f "$TDIR"/synth_${PRE}s$(printf %03d "$R")-map-*.layout-subq512e-r0.8.npz \
          "$TDIR"/synth_${PRE}s$(printf %03d "$R")-map-*.layout-subq128e-r0.8.npz
    rm -f "$OUTW"/demos/boreas/engine/synth_${PRE}s$(printf %03d "$R")-map-*.layout-subq512e-r0.8.npz \
          "$OUTW"/demos/boreas/engine/synth_${PRE}s$(printf %03d "$R")-map-*.layout-subq128e-r0.8.npz
    echo "R $R: ablation tables removed $(date '+%F %T')"
  done
}

stage_qreport() {
  py $S/evaluate.py --tag main --figs
  py $S/recount.py --world "$SYNTH_WORLD" --quota "$SYNTH_QUOTA"
}

stage_timing() {
  local R
  for R in $RS; do if built "$R"; then time_map "$R"; fi; done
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
