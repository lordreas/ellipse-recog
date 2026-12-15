#!/usr/bin/env bash
# The SegMap steps in order (docs/baseline_segmap.md section 8). Each step is one call of this script; the steps that
# take a decision stop for a commit (configs/lidar_benchmarks/segmap_frozen.json).
#   scripts/segmap/run_all.sh setup     environment, native PCL grouping, weights md5
#   scripts/segmap/run_all.sh choice    input-filter step (1 against the authors' value) on the KITTI stage-1
#                                       development queries; then eval_segmap.py choice, freeze --step --pose; commit
#   scripts/segmap/run_all.sh dev       all development runs and the ORACLE query on KITTI 07; then devrule,
#                                       thresholds, freeze --with-thresholds; commit before the first test run
#   scripts/segmap/run_all.sh test      every test sequence once
#   scripts/segmap/run_all.sh time      full chain per query, 400 queries per sensor (processor; nothing else running)
#   scripts/segmap/run_all.sh tables    the three count forms beside the stored rows; perseq; size
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
E=(env -u PYTHONPATH WORK_ROOT="$main/data/work")
py="$main/data/work/envs/segmap/venv/bin/python"
pym="$main/.venv/bin/python"
logd="$main/data/work/demos/segmap/logs"; mkdir -p "$logd"
case "$1" in
  setup) "$main/scripts/tools/mem_run.sh" 10 "$here/setup_env.sh" ;;
  choice)
    "$here/chain.sh" choice --step 1 --root choice_s1
    "$here/chain.sh" choice --step kitti=9,mulran=3,nclt=4 --root choice_s9
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" choice --root choice_s1 --root choice_s9 ;;
  dev)
    "$here/chain.sh" dev
    "$main/scripts/tools/mem_run.sh" 4 "${E[@]}" "$py" "$here/run_segmap.py" run --task kgl --seq 07 --kind own \
      --qside map --root oracle >> "$logd/oracle.log" 2>&1
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" devrule
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" sanity ;;
  test) "$here/chain.sh" test ;;
  time)
    for s in kitti nclt mulran; do
      "$main/scripts/tools/mem_run.sh" 8 "${E[@]}" OMP_NUM_THREADS=4 "$py" "$here/run_segmap.py" time --set "$s" \
        --n 400 --reps 3 --threads 4 >> "$logd/time.log" 2>&1
    done ;;
  tables)
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" tables
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" perseq
    "$main/scripts/tools/mem_run.sh" 8 "${E[@]}" "$py" "$here/run_segmap.py" size ;;
  # rows against our accumulation (section 12): the authors' local map (native) and the scans of ours_ua (same)
  dev_native|dev_same)
    form="${1#dev_}"
    PAR="${PAR:-11}" "$here/chain.sh" dev --form "$form"
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_segmap.py" devrule --method "segmap_$form" ;;
  test_native|test_same) PAR="${PAR:-11}" "$here/chain.sh" test --form "${1#test_}" ;;
  time_native|time_same)
    for s in kitti nclt mulran; do
      "$main/scripts/tools/mem_run.sh" 8 "${E[@]}" OMP_NUM_THREADS=4 "$py" "$here/run_segmap.py" time --set "$s" \
        --n 400 --reps 3 --threads 4 --form "${1#time_}" >> "$logd/time_${1#time_}.log" 2>&1
    done
    "$main/scripts/tools/mem_run.sh" 8 "${E[@]}" "$py" "$here/run_segmap.py" size --form "${1#time_}" ;;
  *) echo "usage: run_all.sh setup|choice|dev|test|time|tables|dev_native|dev_same|test_native|test_same|time_native|time_same"; exit 2 ;;
esac
