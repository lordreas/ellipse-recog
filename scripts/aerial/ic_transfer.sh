#!/usr/bin/env bash
# Image check: the frozen rule (mean_z, thresholds of the 100 km2 tune run unchanged) on other hypothesis files.
#   bash scripts/aerial/ic_transfer.sh <id> [<id> ...]      e.g.  tune-B12.5km-P5-dir-g512-s0  tune-B12.5km-P5-dir-g512-s0-nim
# Strip runs (-s3) take the thresholds of the 100 km2 strip run, single images (-s0) those of the single-image run.
# Modes (MODES, default "half all"): 'half' (each half keeps the threshold it had at 100 km2), 'all' (the frozen
# threshold fitted on all 204 tune queries of 100 km2: single 5.057, strips 4.813 at N = 100), 'all100' (the N = 100
# threshold at every N), 'formula' (u + beta ln(N 0.01 / 1e-3) with the 100 km2 fit).
# NS: the N values (default "5 20 100"); TAG: the score tag (default grad05); ids of 1,000-lists start with h1000-.
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=${TAG:-grad05}
for id in "$@"; do
  case "$id" in
    *-s0|*-s0-nim) src=ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001.json ;;
    *-s3|*-s3-nim) src=ic-tune-B5km-single-dir-g512-s3-grad05-mean_z-tail0.001.json ;;
    *) echo "unknown strip in $id" >&2; exit 2 ;;
  esac
  for mode in ${MODES:-half all}; do
    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_eval.py \
      --scores "ic-scores-$id-$TAG.npz" --field mean --stat z --thr-from "$src" --thr-mode "$mode" --N ${NS:-5 20 100} \
      | sed 's/| sep.*geometry/| geometry/'
  done
done
