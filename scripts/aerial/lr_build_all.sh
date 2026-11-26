#!/usr/bin/env bash
# Learned-retrieval baseline: the descriptor database of the whole 2,460 km2 map (100 pieces), in chunks of 20
# pieces, each under the shared GPU lock (a chunk takes about 8 minutes). Resumable.
#   scripts/aerial/lr_build_all.sh > data/work/demos/aerial/baselines/lr/logs/build_all.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
for r in 0-19 20-39 40-59 60-79 80-99; do
  echo "chunk $r $(date +%T)"
  $G shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lr_build.py --pieces "$r" \
    2>&1 | grep -v -i "warn\|Loading weights"
done
echo "done $(date +%T)"
