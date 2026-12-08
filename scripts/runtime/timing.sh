#!/usr/bin/env bash
# Full-chain timing on the development sets (docs/runtime_cuda.md section 10): all rows of all sets in one job under
# the exclusive GPU lock (one lock request; an exclusive request stops the shared jobs of the other agents).
#   scripts/runtime/timing.sh <tag> [sets] [rows]
#   rows: ours ours_acc bev sc (default all); "ours+" / "ours_acc+" run with the options in OPTS (e.g.
#   fast_nms,lmrule_only,lm_counts). Environment: FE (front-end of ours: gpu, gpuh), N (queries, 400), REPS (3).
set -uo pipefail
cd "$(dirname "$0")/../.."
tag="${1:?tag}"; sets="${2:-kitti nclt mulran}"; rows="${3:-ours ours_acc bev sc}"
# shellcheck disable=SC2086
scripts/runtime/run.sh exclusive "t_all${tag}" scripts/runtime/timing_inner.py "$tag" "$(echo $sets | tr ' ' ',')" $rows
