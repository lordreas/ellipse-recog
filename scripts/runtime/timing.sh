#!/usr/bin/env bash
# Full-chain timing on the development sets (docs/runtime_cuda.md section 10): the rows of one set in one job under
# the exclusive GPU lock (one lock hand-over per set; a few minutes each).
#   scripts/runtime/timing.sh <tag> [sets] [rows]
#   rows: ours ours_acc bev sc (default all); "ours+" / "ours_acc+" run with the options in OPTS (e.g.
#   fast_nms,lmrule_only,lm_counts). Environment: FE (front-end of ours: gpu, gpuh), N (queries, 400), REPS (3).
set -uo pipefail
cd "$(dirname "$0")/../.."
tag="${1:?tag}"; sets="${2:-kitti nclt mulran}"; rows="${3:-ours ours_acc bev sc}"
for s in $sets; do
  # shellcheck disable=SC2086
  scripts/runtime/run.sh exclusive "t_${s}${tag}" scripts/runtime/timing_inner.py "$tag" "$s" $rows
done
