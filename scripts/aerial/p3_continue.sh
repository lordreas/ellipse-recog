#!/usr/bin/env bash
# Part 3, ONE command to continue the real larger map: the map front-end (frozen detector, resumable, repeats every
# 5 min until the +-25 km box is done) in the background, and for each remaining box (default +-12.5 km and +-25 km)
# the frozen runs on tune and report and the candidate-cap check on tune as soon as every chunk of the box is done.
# Needs the tiles of the lead's download; reads them on this machine only. Logs in data/work/demos/aerial/.
#   bash scripts/aerial/p3_continue.sh [12.5 25]
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial
FE=
if pgrep -f "scripts/aerial/bigmap_frontend.py --half-km" > /dev/null; then
  echo "map front-end already running; not started again"
else
  OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py \
    --half-km 25 --detectors harris05_d5k --watch 5 >> $LOG/bigmap_frontend.log 2>&1 &
  FE=$!
fi
RINGS=("$@")
[ ${#RINGS[@]} -eq 0 ] && RINGS=(12.5 25)
bash scripts/aerial/p3_big_when_ready.sh "${RINGS[@]}" >> $LOG/p3_big_rings.log 2>&1
if [ -n "$FE" ]; then wait $FE; fi      # no front-end of our own: exit code 0 (the test alone gave 1)
