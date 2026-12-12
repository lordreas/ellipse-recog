#!/usr/bin/env bash
# Saturation study (docs/synth_saturation.md): every step in order, resumable (a step whose output exists is skipped).
#   scripts/synth_saturation/chain.sh [stage ...]   part 1: prep checks pilot build runs probe report;
#                                                   part 2: worlds quota r900 reduced stats part2report (default: all)
# Every Python job runs under scripts/tools/mem_run.sh, every job with the GPU or more than 2 threads under the shared
# GPU lock; a job above 10 GB of host memory runs through big.sh (exclusive lock).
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

# ---- part 2 (docs/synth_saturation.md sections 3, 5 to 8): the steps of chain2.sh, check2q.sh, r900.sh and
# chain_quota.sh in the order of the study; each script is resumable and stops at its first failing step --------------
stage_worlds() {                  # task A: the two worlds with heights (12 maps, 21 levels), forms check of every world
  for w in h1 h2; do SYNTH_WORLD=$w $S/chain2.sh hprep hbuild hruns hreport forms; done
  SYNTH_WORLD=plane $S/chain2.sh forms
  SYNTH_WORLD=h1 $S/check2q.sh    # check 2 with the quota acting (h2 not run: stock path about 28 GB)
}

stage_quota() {                   # task C: quotas 512 and 128 (cell_cap = quota), timing of every map and quota
  $S/chain_quota.sh qcheck
  for q in 512 128; do SYNTH_WORLD=plane SYNTH_QUOTA=$q $S/chain_quota.sh qbuild qruns qreport; done
  SYNTH_WORLD=plane $S/chain_quota.sh timing
  for w in h1 h2; do
    SYNTH_WORLD=$w $S/chain_quota.sh qmap
    for q in 512 128; do SYNTH_WORLD=$w SYNTH_QUOTA=$q $S/chain_quota.sh qreport; done
  done
}

stage_r900() {                    # R 900 on the whole map, three quotas (needs about 18 GiB per process, 24 GiB limit)
  for w in plane h1 h2; do SYNTH_WORLD=$w $S/r900.sh; done
}

stage_reduced() {                 # plane world from R 900 on the reduced landmark set (proof at R 418, 613, 900 first)
  SYNTH_WORLD=plane $S/chain2.sh b3prep b3proof b3runs
  $MEM 10 $PY $S/reduced.py compare --R 900 --tag red --ref main
}

stage_stats() {                   # table statistics of the worlds with heights above R 900 (count passes)
  for w in h1 h2; do SYNTH_WORLD=$w $S/chain2.sh b4; done
}

stage_part2report() {
  $S/chain2.sh report
  for w in plane h1 h2; do
    for q in 512 128; do SYNTH_WORLD=$w SYNTH_QUOTA=$q $S/chain_quota.sh qreport; done
  done
  $S/chain_quota.sh figs
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(prep checks pilot build runs probe report worlds quota r900 reduced stats part2report)
for st in "${stages[@]}"; do
  echo "=== stage $st $(date '+%F %T')"
  "stage_$st"
done
echo "=== done $(date '+%F %T')"
