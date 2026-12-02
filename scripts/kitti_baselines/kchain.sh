#!/usr/bin/env bash
# KITTI runs of one method, one after the other (memory limit; GPU lock of the main checkout for GPU modes).
#   scripts/kitti_baselines/kchain.sh <cpu|shared|exclusive> <method> <kind> <seq> [seq ...]
# Environment: PY (separate environment), STEP (every k-th query), LIMIT, TAG, OMP_NUM_THREADS (default 4),
# CORES (taskset core list, for KISS-Matcher: 0-7).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mode="$1"; method="$2"; kind="$3"; shift 3
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for s in "$@"; do
  args=(--method "$method" --seq "$s" --kind "$kind" --step "${STEP:-1}")
  [ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
  [ -n "${TAG:-}" ] && args+=(--tag "$TAG")
  "$here/../spires_baselines/job.sh" "kitti_${method}_${s}_${kind}${TAG:-}" "$mode" ../kitti_baselines/run_kitti.py \
    "${args[@]}" | tail -n 1
done
