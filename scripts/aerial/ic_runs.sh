#!/usr/bin/env bash
# Image check (brief "imgcheck", docs/sat_imgcheck.md): score the hypothesis files given as run ids of the pieces agent
# (pc-hyp-pc-<id>.npz), one after the other, one thread, nice 10, at most 4 GB of host memory, no GPU.
#   bash scripts/aerial/ic_runs.sh <tag> <id> [<id> ...]     e.g.  bash scripts/aerial/ic_runs.sh grad05 tune-B12.5km-P5-dir-g512gc-s0
# Extra arguments of ic_score.py go in IC_ARGS (e.g. IC_ARGS="--mosaic").
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1"; shift
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/logs
mkdir -p "$LOG"
for id in "$@"; do
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_score.py \
    --hyp "$RES/pc-hyp-pc-$id.npz" --tag "$tag" ${IC_ARGS:-} > "$LOG/$tag-$id.log" 2>&1
  tail -1 "$LOG/$tag-$id.log"
done
