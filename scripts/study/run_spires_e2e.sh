#!/usr/bin/env bash
# End-to-end runs on Oxford Spires, Christ Church (docs/spires_e2e.md). One process per landmark set; call it under the
# exclusive GPU lock (the engine times are reported):
#   scripts/tools/gpu_lock.sh exclusive scripts/study/run_spires_e2e.sh exp1
#   scripts/tools/gpu_lock.sh exclusive scripts/study/run_spires_e2e.sh exp2 <method>   (best method of experiment 1)
set -uo pipefail
cd "$(dirname "$0")/../.."
L=data/work/demos/spires_e2e/logs
mkdir -p "$L"
run() {   # <set> <method> ...
  local s="$1"; shift
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/spires_e2e.py run --set "$s" --methods "$@" \
    >> "$L/run_$s.log" 2>&1
  grep "scale-x" "$L/run_$s.log" | tail -n "$#"
}
case "$1" in
  exp1)
    for s in obj1 objsub; do
      run "$s" v3_quat_nb_q v3_quat_nb_q_z3 v3_quat_nb_q_rot ours_gpu_quad_comb ours_gpu_tri_comb
    done
    for s in clu1 clusub; do
      run "$s" v3_quat_nb_q v3_quat_nb_q_z3 v3_quat_nb_q_rot ours_gpu_quad_comb
    done ;;
  exp2)
    m="$2"
    for s in objc1 objcsub; do
      run "$s" "$m" "${m}_w2" "${m}_w4"
    done ;;
  *) echo "usage: run_spires_e2e.sh exp1 | exp2 <method>" >&2; exit 2 ;;
esac
