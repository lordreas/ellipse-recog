#!/usr/bin/env bash
# One k-tuple run (brief "tuples"; tune part only) through the GPU lock and the memory limit, log in
# data/work/demos/aerial/tk_logs/<tag>.log.
#   bash scripts/aerial/tk_job.sh <tag> <tk_run.py arguments without --tag>
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/tk_logs
mkdir -p "$L"
tag=$1; shift
$LOCK shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 uv run python \
  scripts/aerial/tk_run.py --tag "$tag" "$@" >> "$L/$tag.log" 2>&1 || { echo "FAILED $tag"; exit 1; }
echo "done $tag"
