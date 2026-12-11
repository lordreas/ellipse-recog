#!/usr/bin/env bash
# Saturation study (docs/synth_saturation.md): every step in order, resumable (a step whose output exists is skipped).
#   scripts/synth_saturation/chain.sh [stage ...]     stages of part 1: prep checks pilot build runs probe report
#                                                     (default: all of part 1)
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain.sh hprep hbuild hruns hreport     part 2, a world with heights
# Every Python job runs under the 10 GB memory limit, every GPU job (and every job with more than 2 threads) under the
# shared GPU lock; a large-memory job runs through big.sh (exclusive lock, raised limits).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1
MEM=/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh
GPU="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared"
PY="env -u PYTHONPATH uv run python"
S=scripts/synth_saturation
# world.R_LIST without 900: the map load of R 900 (101 M landmarks) does not fit the 10 GB limits (stage probe)
RS="9 13 19 28 42 61 90 132 194 285 418 613"
PILOT_RS="9 61 418"
PILOT_SIGMAS=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0
# noise grid of the full run, fixed after the pilot (docs/synth_saturation.md section 2): 0 to 1.0 m in steps of 0.05 m
SIGMAS=$(python3 -c "print(','.join(f'{0.05 * i:.2f}' for i in range(21)))")
OUT=/home/leonard/git/ellipse-recog/data/work/demos/synth_saturation

py()  { $MEM 10 $PY "$@"; }
gpu() { $GPU $MEM 10 $PY "$@"; }

build_map() {                     # select (processor, 9 workers) and table (GPU), each under the shared lock
  gpu $S/build.py select --R "$1"
  gpu $S/build.py table --R "$1"
}

run_map() {                       # resumable pieces of at most 55 minutes per GPU hold
  local R=$1 tag=$2 sig=$3
  for _ in 1 2 3 4; do
    gpu $S/run.py map --R "$R" --sigmas "$sig" --control --tag "$tag" --stop-min 55
  done
}

stage_prep() {
  py $S/build.py counts
  py $S/run.py queries
  build_map 9
}

stage_checks() {                  # checks 2 (smallest map and one map with the quota acting), 1, 4
  for R in 9 42; do
    build_map $R
    py $S/build.py stock --R $R
    gpu $S/run.py map --R $R --sigmas 0,0.1,0.3 --control --tag check
    gpu $S/run.py map --R $R --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
    py $S/checks.py identity --R $R --tag check
  done
  py $S/checks.py zero --R 9 --tag check
  py $S/build.py nested --R 9 --R2 13
  py $S/build.py nested --R 13 --R2 42
}

stage_pilot() {
  for R in $PILOT_RS; do build_map $R; run_map $R pilot $PILOT_SIGMAS; done
  py $S/evaluate.py --tag pilot
}

stage_build() {
  for R in $RS; do build_map $R; done
}

stage_runs() {
  for R in $RS; do run_map $R main "$SIGMAS"; done
}

stage_probe() {                   # load test of the 101 M landmark map (R 900) under the 10 GB host limit; files removed
  [ -f $OUT/checks/load_trace_R613.json ] || gpu $S/run.py loadtrace --R 613      # host memory per load step
  py $S/build.py probe --R 900
  set +e
  gpu $S/run.py loadprobe --R 900
  rc=$?
  set -e
  mkdir -p $OUT/checks
  echo "{\"R\": 900, \"exit_code\": $rc}" > $OUT/checks/load_probe_R900_exit.json
  py $S/build.py probe --R 900 --remove
}

stage_report() {
  py $S/checks.py zero --R 9 --tag main
  py $S/checks.py zplane --tag main
  py $S/checks.py control --tag main
  py $S/checks.py repeat
  py $S/evaluate.py --tag main --figs
}

# ---- part 2: worlds with heights (SYNTH_WORLD = h1 | h2), outputs in OUT/<world>/ -----------------------------------
run_auto() {                      # one map: table form and lock from run.py plan; resumable pieces
  local R=$1 tag=$2 sig=$3 lock form host gmem
  read -r lock form host gmem < <(py $S/run.py plan --R "$R")
  echo "run R $R: lock $lock, form $form, host $host GB, GPU $gmem GB"
  for _ in 1 2 3 4 5 6; do
    if [ "$lock" = shared ]; then
      gpu $S/run.py map --R "$R" --sigmas "$sig" --control --tag "$tag" --form "$form" --stop-min 25
    else
      $S/big.sh "$host" "$gmem" $PY $S/run.py map --R "$R" --sigmas "$sig" --control --tag "$tag" --form "$form" \
        --stop-min 55
    fi
  done
}

stage_hprep() {                   # queries, smallest map, check 2 (smallest map), checks 1 and 4
  py $S/run.py queries
  build_map 9
  py $S/build.py stock --R 9
  gpu $S/run.py map --R 9 --sigmas 0,0.1,0.3 --control --tag check
  gpu $S/run.py map --R 9 --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
  py $S/checks.py identity --R 9 --tag check
  py $S/checks.py zero --R 9 --tag check
  py $S/build.py nested --R 9 --R2 13
  py $S/build.py nested --R 13 --R2 42
}

stage_hbuild() {
  for R in $RS; do build_map $R; done
}

stage_hruns() {
  for R in $RS; do run_auto $R main "$SIGMAS"; done
}

stage_hreport() {
  py $S/checks.py zero --R 9 --tag main
  py $S/checks.py zplane --tag main
  py $S/checks.py control --tag main
  py $S/evaluate.py --tag main --figs
  py $S/recount.py --world "$SYNTH_WORLD"
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(prep checks pilot build runs probe report)
for st in "${stages[@]}"; do
  echo "=== stage $st $(date '+%F %T')"
  "stage_$st"
done
echo "=== done $(date '+%F %T')"
