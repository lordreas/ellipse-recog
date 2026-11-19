#!/usr/bin/env bash
# Glen Shields validation runs of docs/spires_e2e.md (configs/boreas/corners_gs.toml). Call it under the exclusive GPU
# lock (times are reported); maps and engine caches first with scripts/study/map_prebuild.py (processor):
#   scripts/tools/gpu_lock.sh exclusive scripts/study/run_corners_gs.sh ref       frozen methods (identity run)
#   scripts/tools/gpu_lock.sh exclusive scripts/study/run_corners_gs.sh corners   objects plus corners, w = 1, 2, 4
set -uo pipefail
cd "$(dirname "$0")/../.."
L=data/work/demos/spires_e2e/logs
mkdir -p "$L"
run() {   # <run id> <method> ...
  local id="$1"; shift
  if [ -e "data/work/runs/$id" ]; then echo "data/work/runs/$id exists" >&2; return 2; fi
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python -m ellipse_recog.eval.run \
    --config configs/boreas/corners_gs.toml --methods "$@" --run-id "$id" > "$L/run_$id.log" 2>&1
  tail -n 3 "$L/run_$id.log"
}
case "$1" in
  ref) run scale-x-gs-val-ref ours_gpu_quad_comb ours_gpu_tri_comb v3_quat_nb_q ;;
  corners) run scale-x-gs-val-corners tri_corners_w1 tri_corners_w2 tri_corners_w4 \
             v3nbq_corners_w1 v3nbq_corners_w2 v3nbq_corners_w4 ;;
  *) echo "usage: run_corners_gs.sh ref | corners" >&2; exit 2 ;;
esac
