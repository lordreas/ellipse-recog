#!/usr/bin/env bash
# Main comparison on sets A, B, B2 (outbound map), as parallel method groups, then one merged report.
# Usage: scripts/boreas/run_main.sh [TAG] [extra runner args...]
# Methods share the machine: absolute times are inflated by contention (see docs/boreas_log.md).
set -uo pipefail
cd "$(dirname "$0")/../.."
TAG=${1:-$(date +%Y%m%d-%H%M)}
shift || true
mkdir -p data/work/logs
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
  local name=$1; shift
  env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml \
      --run-id "$TAG-$name" --resume --methods "$@" "${EXTRA[@]}" > "data/work/logs/run-$TAG-$name.log" 2>&1
  echo "group $name exit $?"
}
EXTRA=("$@")
run refs keyframe_oracle scan_context btc std &
run visual visual &
run l1 ours_l1 feature_first_l1 association_l1 &
run l2a ours_l2_rgb ours_l2_desc &
run l2b ours_l2_dino ours_l2_clip &
run l2c feature_first_l2_clip association_l2_clip &
run l3 ours_l3 ours_l3_clip feature_first_l3_clip association_l3_clip &
wait
dirs=(data/work/runs/"$TAG"-{refs,visual,l1,l2a,l2b,l2c,l3})
env -u PYTHONPATH uv run python -m ellipse_recog.eval.merge "data/work/runs/merged-$TAG" "${dirs[@]}" --figures
