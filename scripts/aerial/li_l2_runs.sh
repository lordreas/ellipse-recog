#!/usr/bin/env bash
# L2 (agent "litideas"): exact local consensus by interval stabbing on the best 300 hypotheses of the vote list and
# of its not-in-map control. Usage: bash scripts/aerial/li_l2_runs.sh <name suffix> [li_l2.py options...]
#   bash scripts/aerial/li_l2_runs.sh r1                        # radius 1 m, scale 1
#   bash scripts/aerial/li_l2_runs.sh r1s3 --scales 0.98,0.99,1.0
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
suf="$1"; shift
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
mkdir -p "$LOG"
W=${WORKERS:-3}
for kind in "" "-nim"; do
  nice -n 10 scripts/tools/mem_run.sh 9 env -u PYTHONPATH uv run python scripts/aerial/li_l2.py \
    --list "pc-hyp1000-pc-tk2460-t12-g512-s0${kind}-ordnfa" --N 300 --name "s0${kind}-${suf}" --workers "$W" "$@" \
    > "$LOG/l2-s0${kind}-${suf}.log" 2>&1
done
