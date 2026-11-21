#!/usr/bin/env bash
# Query packs against a map of scripts/cross with the methods of configs/limits/cross_limits.toml, with the peak RAM
# of the run (docs/scale_limits.md):
#   scripts/limits/cross_run.sh <map spec> <run-id> "<packs>" "<methods>" [gpu GB]
# e.g. scripts/limits/cross_run.sh joint:limits-s250 limits-shift-s250 "gs-val" "v3_quat_nb_q8_cl ours_cpu_v3_cl"
#      scripts/limits/cross_run.sh joint:e500 limits-e500 "gs-val fw@20 cc venman@4 d2@4" "v3_quat_nb_q8" 14
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
export BOREAS_ROOT="${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
lock="${GPU_LOCK:-/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh}"
map="$1"; id="$2"; packs="$3"; methods="$4"; gb="${5:-4}"
cfg="${CONFIG-configs/limits/cross_limits.toml}"          # CONFIG="": configs/cross/cross.toml (checked against its sources)
cfgarg=(); if [ -n "$cfg" ]; then cfgarg=(--config "$cfg"); fi
# SNAP: a folder with copies of src/ and scripts/ (git archive HEAD src scripts) whose cross.py runs (edits of the
# worktree do not reach a long run)
if [ -n "${SNAP:-}" ]; then py=("$root/.venv/bin/python" "$SNAP/scripts/cross/cross.py"); else
  py=(uv run python scripts/cross/cross.py); fi
L="$WORK_ROOT/demos/limits/logs"
mkdir -p "$L"
log="$L/$id.log"
/usr/bin/time -v nice -n 10 scripts/tools/mem_run.sh 10 "$lock" shared env -u PYTHONPATH "${py[@]}" run \
  "${cfgarg[@]}" --map "$map" --packs $packs --methods $methods --run-id "$id" --gpu-gb "$gb" >> "$log" 2>&1
echo "exit $? $id"; grep -v Warning "$log" | grep -E "^$id|Maximum resident|Elapsed \(wall|Killed|rror" | tail -20
