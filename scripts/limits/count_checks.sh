#!/usr/bin/env bash
# The count against the float64 count at the pooled pose (scripts/limits/count_check.py) on the moved Glen Shields
# maps, option on and the pinned control, triples, 8-byte quads and the CPU engine. Rows appended to
# $WORK_ROOT/demos/limits/tables/count_check.jsonl.
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
export BOREAS_ROOT="${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
lock="${GPU_LOCK:-/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh}"
L="$WORK_ROOT/demos/limits/logs"
for s in ${SHIFTS:-s0 s250 s1000}; do
  nice -n 10 scripts/tools/mem_run.sh 8 "$lock" shared env -u PYTHONPATH uv run python scripts/limits/count_check.py \
    --map "joint:limits-$s" --methods ours_gpu_tri_comb_cl ours_gpu_tri_comb_pin v3_quat_nb_q8_cl v3_quat_nb_q8_pin \
    ours_cpu_v3_cl ours_cpu_v3_pin > "$L/count_check-$s.log" 2>&1
  echo "exit $? $s"; grep '^{' "$L/count_check-$s.log"
done
