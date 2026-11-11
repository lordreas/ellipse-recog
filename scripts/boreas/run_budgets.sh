#!/usr/bin/env bash
# Recall against back-end budget (plan section 9), sequential on an otherwise idle machine, no ICP.
set -uo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for b in 0.1 0.5 2.0; do
  env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/improve.toml --methods ours_l3_kfq_more \
      --split all --budget $b --no-refine --run-id budget-$b-ours --resume > data/work/logs/run-budget-$b-ours.log 2>&1
  env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml \
      --methods visual btc std scan_context_top50 ours_l3_clip --budget $b --no-refine --run-id budget-$b-main --resume \
      > data/work/logs/run-budget-$b-main.log 2>&1
  echo "budget $b done"
done
