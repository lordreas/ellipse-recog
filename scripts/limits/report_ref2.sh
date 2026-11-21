#!/usr/bin/env bash
# Comparisons of the second part of docs/scale_limits.md (2026-11-21), query by query (scripts/limits/compare.py;
# JSON in $WORK_ROOT/demos/limits/tables/ref2_*.json):
#   scripts/limits/report_ref2.sh old|ref2|ids|e500|all5bu
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
T="$WORK_ROOT/demos/limits/tables"
mkdir -p "$T"
cmp() {  # <run:method> <run:method>...
  local tag="${2//\//_}"
  env -u PYTHONPATH uv run python scripts/limits/compare.py "$@" --list 6 --json "$T/ref2_${tag//:/_}.json" \
    2>&1 | grep -v Warning
}
case "${1:-ref2}" in
  old)      # count_local = false with the code of 2026-11-21 against the stored runs
    cmp scale-k-gs-validation-tri_comb-nr:ours_gpu_tri_comb limits-old-gs-val:ours_gpu_tri_comb_old
    cmp scale-c3-g8-gs-val:v3_quat_nb_q8 limits-old-gs-val:v3_quat_nb_q8_old
    cmp scale-v-gs-val-D2:v3_quat_nb_q limits-old-gs-val:v3_quat_nb_q_old
    cmp scale-c3-cpu-gs-val:ours_cpu_v3 ref2-cpu-gs-val:ours_cpu_v3_old
    ;;
  ref2)     # the new reference runs against the runs of 2026-11-20 with count_local on
    cmp limits-cl-gs-val:ours_gpu_tri_comb_cl ref2-gpu-gs-val:ours_gpu_tri_comb
    cmp limits-cl-gs-val:v3_quat_nb_q8_cl ref2-gpu-gs-val:v3_quat_nb_q8
    cmp limits-cl-gs-val:v3_quat_nb_q_cl ref2-gpu-gs-val:v3_quat_nb_q
    cmp limits-cl-gs-val:ours_cpu_v3_cl ref2-cpu-gs-val:ours_cpu_v3 ref2-cpu-gs-val:ours_cpu_v3_8
    cmp limits-cl-gs-test:ours_gpu_tri_comb_cl ref2-gpu-gs-test:ours_gpu_tri_comb
    cmp limits-cl-gs-test:v3_quat_nb_q8_cl ref2-gpu-gs-test:v3_quat_nb_q8 ref2-gpu-gs-test:v3_quat_nb_q
    cmp limits-cl-gs-test:ours_cpu_v3_cl ref2-cpu-gs-test:ours_cpu_v3 ref2-cpu-gs-test:ours_cpu_v3_8
    cmp limits-cl-fw:ours_gpu_tri_comb_cl ref2-gpu-fw:ours_gpu_tri_comb
    cmp limits-cl-fw:v3_quat_nb_q8_cl ref2-gpu-fw:v3_quat_nb_q8 ref2-gpu-fw:v3_quat_nb_q ref2-cpu-fw:ours_cpu_v3 \
      ref2-cpu-fw:ours_cpu_v3_8
    ;;
  ids)      # the layout load and the triples' hash table against the reference runs (the same defaults)
    cmp ref2-gpu-gs-val:ours_gpu_tri_comb ref2-id-gs-val:ours_gpu_tri_comb
    cmp ref2-gpu-gs-val:v3_quat_nb_q8 ref2-id-gs-val:v3_quat_nb_q8
    cmp ref2-gpu-gs-val:v3_quat_nb_q ref2-id-gs-val:v3_quat_nb_q
    cmp ref2-gpu-fw:ours_gpu_tri_comb ref2-id-fw:ours_gpu_tri_comb
    cmp ref2-gpu-fw:v3_quat_nb_q8 ref2-id-fw:v3_quat_nb_q8
    ;;
  e500)
    env -u PYTHONPATH uv run python scripts/limits/compare_packs.py limits-e500:v3_quat_nb_q8_cl ref2-e500:v3_quat_nb_q8
    env -u PYTHONPATH uv run python scripts/limits/compare_packs.py limits-e500:v3_quat_nb_q_cl ref2-e500:v3_quat_nb_q
    env -u PYTHONPATH uv run python scripts/limits/report_e500.py ref2-e500
    ;;
  all5bu)   # the new cross-dataset reference against the stored joint run (16-byte quads / triples, float32 count)
    for pk in gs-val gs-test fw cc venman d2; do
      cmp "cross-joint-all5bu/$pk:v3_quat_nb_q" "ref2-cross-all5bu/$pk:v3_quat_nb_q8"
      cmp "cross-joint-all5bu/$pk:ours_gpu_tri_comb" "ref2-cross-all5bu/$pk:ours_gpu_tri_comb"
    done
    ;;
esac
