#!/usr/bin/env bash
# One k-tuple run (brief "tuples"; tune part only) through the GPU lock and the memory limit, log in
# data/work/demos/aerial/tk_logs/<tag>.log.
#   bash scripts/aerial/tk_job.sh <tag> <tk_run.py arguments without --tag>
# GPU memory (the lead's rule of 2026-11-24 23:00: at most 9 GB over all my processes): every job is capped at GPU_GB
# (default 4.5 GB, the caching allocator of the process) and holds one of two slots (personal locks): slot "a" for the
# single-map runs (--single), slot "b" for the piece runs; so at most two of my jobs use the GPU at a time.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/tk_logs
mkdir -p "$L" "$WORK_ROOT/locks"
tag=$1; shift
case " $* " in *" --single "*) slot=a ;; *) slot=b ;; esac
SLOT=${SLOT:-$slot}
flock "$WORK_ROOT/locks/tk_slot_$SLOT.lock" \
  $LOCK shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 uv run python \
  scripts/aerial/tk_run.py --tag "$tag" "$@" --gpu-gb "${GPU_GB:-4.5}" >> "$L/$tag.log" 2>&1 \
  || { echo "FAILED $tag"; exit 1; }
echo "done $tag"
