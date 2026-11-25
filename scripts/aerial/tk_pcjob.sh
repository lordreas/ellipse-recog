#!/usr/bin/env bash
# One pc_run.py run (the triple path of the piece engine) through the GPU lock and the memory limit, for the strip
# runs of the brief "tuples" (tune only); a run that stops for want of GPU memory is started again (pc_run skips the
# pieces it has saved), at most 10 times. Log in data/work/demos/aerial/tk_logs/<tag>.log.
#   bash scripts/aerial/tk_pcjob.sh <tag> <pc_run.py arguments without --tag>
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/tk_logs
tag=$1; shift
for try in $(seq 1 10); do
  if $LOCK shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python \
      scripts/aerial/pc_run.py --tag "$tag" --gpu-gb "${GPU_GB:-3.5}" "$@" > "$L/$tag.try$$.log" 2>&1; then
    cat "$L/$tag.try$$.log" >> "$L/$tag.log"; rm -f "$L/$tag.try$$.log"; echo "done $tag"; exit 0
  fi
  cat "$L/$tag.try$$.log" >> "$L/$tag.log"
  grep -q "out of memory\|OutOfMemory" "$L/$tag.try$$.log" || break
  sleep 60
done
rm -f "$L/$tag.try$$.log"
echo "FAILED $tag"; exit 1
