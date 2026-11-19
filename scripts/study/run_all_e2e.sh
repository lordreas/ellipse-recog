#!/usr/bin/env bash
# The GPU chain of docs/spires_e2e.md in one exclusive lock: Spires experiment 1 (again, with --force), Glen Shields
# reference and corner runs.   scripts/tools/gpu_lock.sh exclusive scripts/study/run_all_e2e.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
L=data/work/demos/spires_e2e/logs
for s in obj1 objsub; do
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/spires_e2e.py run --set "$s" --force \
    --methods v3_quat_nb_q v3_quat_nb_q_z3 v3_quat_nb_q_rot ours_gpu_quad_comb ours_gpu_tri_comb >> "$L/run_$s.log" 2>&1
done
for s in clu1 clusub; do
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/spires_e2e.py run --set "$s" --force \
    --methods v3_quat_nb_q v3_quat_nb_q_z3 v3_quat_nb_q_rot ours_gpu_quad_comb >> "$L/run_$s.log" 2>&1
done
grep -h "scale-x" "$L"/run_obj1.log "$L"/run_objsub.log "$L"/run_clu1.log "$L"/run_clusub.log | tail -n 18
scripts/study/run_corners_gs.sh ref
scripts/study/run_corners_gs.sh corners
