#!/usr/bin/env bash
# Part 2 of the saturation study (docs/synth_saturation.md): worlds with heights, larger maps, reduced landmark set.
# Resumable (a step whose output exists is skipped). The world comes from SYNTH_WORLD (plane | h1 | h2).
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain2.sh hprep hbuild hruns hreport    task A (also h2)
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain2.sh b1                            R = 900 on the whole map (also plane, h2)
#   scripts/synth_saturation/chain2.sh b3prep b3proof b3runs                        plane world from R = 900 (reduced set)
#   scripts/synth_saturation/chain2.sh r900                                         R = 900 on the whole map, three worlds
#   SYNTH_WORLD=h1 scripts/synth_saturation/chain2.sh b4                            table statistics above R = 900
#   scripts/synth_saturation/chain2.sh report                                       tables, figures, recount (all worlds)
# Every Python job runs under mem_run.sh; every job with a GPU or with more than 2 threads under the shared GPU lock, in
# pieces of at most 30 minutes; a job above 10 GB (host) or 9 GB (GPU) runs through big.sh (exclusive lock).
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
BIG="1320 1940 2830"
SIGMAS=$(python3 -c "print(','.join(f'{0.05 * i:.2f}' for i in range(21)))")

py()  { $MEM 10 $PY "$@"; }
gpu() { $GPU $MEM 10 $PY "$@"; }

build_cpu() {                     # build.py (the stream of part 1): select and table, each under the shared lock
  gpu $S/build.py select --R "$1"
  gpu $S/build.py table --R "$1"
}

build_gpu() {                     # gbuild.py (GPU stream, bit-equal map triples): selection, then table and files
  gpu $S/gbuild.py build --R "$1" --stage select "${@:2}"
  gpu $S/gbuild.py build --R "$1" "${@:2}"
}

run_auto() {                      # one map: table form and lock from run.py plan; resumable pieces
  local R=$1 tag=$2 sig=$3 lock form host gmem
  read -r lock form host gmem < <(py $S/run.py plan --R "$R")
  echo "run R $R: lock $lock, form $form, host $host GB, GPU $gmem GB"
  for _ in 1 2 3 4 5 6; do
    if [ "$lock" = shared ]; then
      gpu $S/run.py map --R "$R" --sigmas "$sig" --control --tag "$tag" --form "$form" --stop-min 25
    else
      $S/big.sh "$host" "$gmem" $PY $S/run.py map --R "$R" --sigmas "$sig" --control --tag "$tag" --form "$form" \
        --stop-min 9
    fi
  done
}

stage_hprep() {                   # queries, smallest map, check 2 (smallest map), checks 1 and 4, stream check
  py $S/run.py queries
  build_cpu 9
  py $S/build.py stock --R 9
  gpu $S/run.py map --R 9 --sigmas 0,0.1,0.3 --control --tag check
  gpu $S/run.py map --R 9 --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
  py $S/checks.py identity --R 9 --tag check
  py $S/checks.py zero --R 9 --tag check
  py $S/build.py nested --R 9 --R2 13
  py $S/build.py nested --R 13 --R2 42
  build_cpu 61                    # the GPU stream against build.py on a map of this world
  build_gpu 61 --kind g
  py $S/gbuild.py compare --R 61 --kind g
}

stage_hbuild() {
  for R in $RS; do build_gpu $R; done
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

stage_forms() {                   # table forms f32 and x8 on one map (both fit under the shared lock): equal answers
  for _ in 1 2 3; do
    gpu $S/run.py map --R 285 --sigmas "$SIGMAS" --control --tag x8 --form x8 --stop-min 25
  done
  py $S/checks.py forms --R 285 --tag main --tag2 x8
}

stage_b1() {                      # R = 900 on the whole map
  build_gpu 900
  run_auto 900 main "$SIGMAS"
}

stage_b3prep() {                  # plane world: tile counts to R = 2830, tables of the larger maps from the whole stream
  gpu $S/build.py counts_big
  for R in $BIG; do build_gpu "$R" --table-only --orig rank; done
}

reduced_map() {
  local R=$1
  for _ in 1 2 3 4 5 6 7 8; do
    gpu $S/reduced.py run --R "$R" --sigmas "$SIGMAS" --control --tag red --stop-min 25
  done
}

stage_b3proof() {                 # the reduced landmark set against the whole map (part 1; R 900 does not load whole)
  for R in 613 418; do
    reduced_map $R
    py $S/reduced.py compare --R $R --tag red --ref main
  done
}

stage_b3runs() {                  # plane world from R 900 on the reduced set
  for R in 900 $BIG; do reduced_map "$R"; done
}

stage_r900() {                    # R 900 on the whole map in the three worlds (needs about 20 GB of host memory per
  local w                         # process: stops in big.sh while the machine limits a process to 16 GB)
  for w in plane h1 h2; do
    SYNTH_WORLD=$w build_gpu 900
    SYNTH_WORLD=$w run_auto 900 main "$SIGMAS"
  done
}

stage_b4() {                      # table statistics of the larger maps of a world with heights (count passes only)
  for R in $BIG; do
    gpu $S/gbuild.py stats --R "$R" --stage select
    gpu $S/gbuild.py stats --R "$R"
  done
}

stage_report() {
  for w in plane h1 h2; do
    SYNTH_WORLD=$w $MEM 10 $PY $S/evaluate.py --tag main --figs
    SYNTH_WORLD=$w $MEM 10 $PY $S/recount.py --world $w
  done
  py $S/evaluate.py --compare
}

stages=("$@")
for st in "${stages[@]}"; do
  echo "=== stage $st ($SYNTH_WORLD) $(date '+%F %T')"
  "stage_$st"
done
echo "=== done $(date '+%F %T')"
