#!/usr/bin/env bash
# Runs of the agent "scaling" (docs/sat_scaling.md; TUNE PART ONLY). One step per call:
#   bash scripts/aerial/sc_chain.sh time        # all 100 pieces of the 2,460 km2 map, 4 jobs of 25 pieces, pieces
#                                               # nearest the flight area first (sc_run.py, tag sc-time)
#   bash scripts/aerial/sc_chain.sh batch255    # verification in batches of 255 groups (S4e), the 4 flight pieces
#   bash scripts/aerial/sc_chain.sh resident    # pieces resident on the GPU, query by query (sc_resident.py)
# Every job holds the exclusive GPU lock (times and memory are reported) and a memory limit of 10 GB.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/scaling/logs
mkdir -p "$L"
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
# pieces ordered by their distance from the corner of pieces 44, 45, 54, 55 (the flight area)
ORDER=(44,45,54,55,34,35,43,46,53,56,64,65,33,36,63,66,24,25,42,47,52,57,74,75,23
       26,32,37,62,67,73,76,22,27,72,77,14,15,41,48,51,58,84,85,13,16,31,38,61,68
       83,86,12,17,21,28,71,78,82,87,11,18,81,88,4,5,40,49,50,59,94,95,3,6,30
       39,60,69,93,96,2,7,20,29,70,79,92,97,1,8,10,19,80,89,91,98,0,9,90,99)
case "$1" in
  time)
    for k in 0 1 2 3; do
      echo "job $k start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$L/sc-time.log"
      $LOCK exclusive $PY scripts/aerial/sc_run.py --tag sc-time --pieces "${ORDER[$k]}" >> "$L/sc-time.log" 2>&1
    done ;;
  batch255)
    $LOCK exclusive $PY scripts/aerial/sc_run.py --tag sc-b255 --pieces 44,45,54,55 --batch 255 --no-orig \
      >> "$L/sc-b255.log" 2>&1 ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
