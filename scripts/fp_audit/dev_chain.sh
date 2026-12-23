#!/usr/bin/env bash
# Split counts on the development maps on disk (docs/fp_audit.md): map-only step, then the stored dev queries.
set -u
cd "$(dirname "$0")/../.."
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/fp_audit/objcount.py "$@"; }
for k in ours_u_Riverside01 ours_u_DCC01 lm_test2 control_kitti00_lm_test2; do
  [ -f data/work/demos/fp_audit/obj/${k}_views.npz ] || run devviews "$k"
done
run devqueries
