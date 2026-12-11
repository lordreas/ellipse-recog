#!/usr/bin/env bash
# The UniLGL steps in order (docs/baseline_unilgl.md section 8). Each step is one call of this script; the steps that
# take a decision stop for a commit (the frozen values go into configs/lidar_benchmarks/unilgl_frozen.json).
#   scripts/unilgl/run_all.sh setup     environment and C++ module; prints the checkpoint md5
#   scripts/unilgl/run_all.sh choice    intensity factor per sensor: two candidate runs on development data, then
#                                       eval_unilgl.py choice; freeze the factors (eval_unilgl.py freeze --intensity
#                                       ...) and commit
#   scripts/unilgl/run_all.sh dev       all development runs with the frozen factors; then eval_unilgl.py devscore,
#                                       rescore --field <choice>, thresholds, freeze --score <choice> --with-thresholds;
#                                       commit before the first test run
#   scripts/unilgl/run_all.sh test      every test sequence once (shared GPU lock, chunks of a few minutes)
#   scripts/unilgl/run_all.sh time      full chain per query, 400 queries per sensor, exclusive GPU lock per set
#   scripts/unilgl/run_all.sh tables    the three count forms beside ours and BEVPlace++ (tables.md, counts_b.json)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
E=(env -u PYTHONPATH WORK_ROOT="$main/data/work" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4)
py="$main/data/work/envs/unilgl/venv/bin/python"
pym="$main/.venv/bin/python"
ckpt="$main/data/work/envs/unilgl/ckpt/checkpoint_epoch_19.pth.tar"
need_ckpt() { [ -f "$ckpt" ] || { echo "checkpoint missing: $ckpt (docs/baseline_unilgl.md section 1)"; exit 2; }; }
case "$1" in
  setup) "$main/scripts/tools/mem_run.sh" 10 "$here/setup_env.sh" ;;
  choice)
    need_ckpt
    "$here/chain.sh" choice --root choice_a --iscale kitti=255,mulran=1,nclt=1
    "$here/chain.sh" choice --root choice_b --iscale kitti=1,mulran=0.125,nclt=1
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" choice --root choice_a --root choice_b ;;
  sanity)                                 # KITTI 07: single scan and the ORACLE input (development data only)
    need_ckpt
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" nice -n 10 "$py" \
      "$here/run_unilgl.py" sanity --seq 07 >> "$main/data/work/demos/unilgl/logs/sanity.log" 2>&1
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" sanity --seq 07 ;;
  sanity_mulran)                          # Riverside01 -> 03: ORACLE input on 1,500 evenly spread queries
    need_ckpt
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" nice -n 10 "$py" \
      "$here/run_unilgl.py" sanity --data mulran --map Riverside01 --seq Riverside03 --limit 1500 \
      >> "$main/data/work/demos/unilgl/logs/sanity.log" 2>&1
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" sanity_mulran ;;
  dev) need_ckpt; "$here/chain.sh" dev
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" devscore ;;
  test) need_ckpt; "$here/chain.sh" test ;;
  time)
    need_ckpt
    for s in kitti nclt mulran; do
      "$main/scripts/tools/gpu_lock.sh" exclusive "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$py" \
        "$here/run_unilgl.py" time --set "$s" --n 400 --reps 3 >> "$main/data/work/demos/unilgl/logs/time.log" 2>&1
    done ;;
  tables) "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" tables ;;
  # second row, 10 joined scans (docs/baseline_unilgl.md section 13); intensity factors and score as frozen
  dev_j10) need_ckpt; "$here/chain.sh" dev --form j10
    "$here/chain.sh" oracle --form j10gt                  # ORACLE diagnosis: ground-truth poses on the query side
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$pym" "$here/eval_unilgl.py" devj10 ;;
  test_j10) need_ckpt; "$here/chain.sh" test --form j10 ;;
  time_j10)
    need_ckpt
    for s in kitti nclt mulran; do
      "$main/scripts/tools/gpu_lock.sh" exclusive "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$py" \
        "$here/run_unilgl.py" time --set "$s" --n 400 --reps 3 --form j10 >> "$main/data/work/demos/unilgl/logs/time_j10.log" 2>&1
    done ;;
  *) echo "usage: run_all.sh setup|choice|dev|test|time|tables|dev_j10|test_j10|time_j10"; exit 2 ;;
esac
