#!/usr/bin/env bash
# Query-by-query comparisons of docs/scale_limits.md against the stored reference runs (scripts/limits/compare.py;
# JSON in $WORK_ROOT/demos/limits/tables/refs_<run>_<method>.json):
#   scripts/limits/report_refs.sh identity|count_local|shift0
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
T="$WORK_ROOT/demos/limits/tables"
mkdir -p "$T"
cmp() {  # <reference run:method> <run:method>
  local tag="${2//\//_}"
  env -u PYTHONPATH uv run python scripts/limits/compare.py "$1" "$2" --list 6 --json "$T/refs_${tag//:/_}.json" \
    2>&1 | grep -v Warning
}
case "${1:-identity}" in
  identity)      # the final code, options off (keys widened, load path), Glen Shields validation
    cmp scale-k-gs-validation-tri_comb-nr:ours_gpu_tri_comb limits-k2-gs-val:ours_gpu_tri_comb
    cmp scale-v-gs-val-D2:v3_quat_nb_q limits-v2-gs-val:v3_quat_nb_q
    cmp scale-c3-g8-gs-val:v3_quat_nb_q8 limits-c2-gs-val:v3_quat_nb_q8
    cmp scale-c3-cpu-gs-val:ours_cpu_v3 limits-c2-gs-val:ours_cpu_v3
    cmp limits-v2-gs-val:v3_quat_nb_q limits-v2b-gs-val:v3_quat_nb_q      # two runs of the same code
    ;;
  count_local)   # the option on against the stored references (one run each)
    cmp scale-k-gs-validation-tri_comb-nr:ours_gpu_tri_comb limits-cl-gs-val:ours_gpu_tri_comb_cl
    cmp scale-c3-g8-gs-val:v3_quat_nb_q8 limits-cl-gs-val:v3_quat_nb_q8_cl
    cmp scale-v-gs-val-D2:v3_quat_nb_q limits-cl-gs-val:v3_quat_nb_q_cl
    cmp scale-c3-cpu-gs-val:ours_cpu_v3 limits-cl-gs-val:ours_cpu_v3_cl
    cmp scale-k-gs-test-tri_comb-nr:ours_gpu_tri_comb limits-cl-gs-test:ours_gpu_tri_comb_cl
    cmp scale-c3-g8-gs-test:v3_quat_nb_q8 limits-cl-gs-test:v3_quat_nb_q8_cl
    cmp scale-c3-cpu-gs-test:ours_cpu_v3 limits-cl-gs-test:ours_cpu_v3_cl
    cmp scale-k-fw-tri-comb:ours_gpu_tri_comb limits-cl-fw:ours_gpu_tri_comb_cl
    cmp scale-c3-g8-fw:v3_quat_nb_q8 limits-cl-fw:v3_quat_nb_q8_cl
    ;;
  shift0)        # the moved-map runs at 0 km against the stored references
    cmp scale-k-gs-validation-tri_comb-nr:ours_gpu_tri_comb limits-shift-s0/gs-val:ours_gpu_tri_comb_pin
    cmp scale-c3-g8-gs-val:v3_quat_nb_q8 limits-shift-s0/gs-val:v3_quat_nb_q8_pin
    cmp scale-c3-cpu-gs-val:ours_cpu_v3 limits-shift-s0/gs-val:ours_cpu_v3_pin
    cmp limits-cl-gs-val:ours_gpu_tri_comb_cl limits-shift-s0/gs-val:ours_gpu_tri_comb_cl
    cmp limits-cl-gs-val:v3_quat_nb_q8_cl limits-shift-s0/gs-val:v3_quat_nb_q8_cl
    cmp limits-cl-gs-val:ours_cpu_v3_cl limits-shift-s0/gs-val:ours_cpu_v3_cl
    ;;
esac
