#!/usr/bin/env bash
# Farm-loop check (docs/farm_check.md): odometry (processor), test 1, test 2, landmark statistics (GPU, shared lock),
# one job after the other.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
out="$main/data/work/demos/farm_check"; mkdir -p "$out/logs"
py="$main/.venv/bin/python"
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work BOREAS_ROOT=$main/data/boreas OMP_NUM_THREADS=4)
log() { echo "$(date '+%F %T') $*" >> "$out/logs/chain.log"; }
cd "$here"
log start
"$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$py" farm_run.py odo >> "$out/logs/odo.log" 2>&1; log "odo exit $?"
for c in test1 test2 lmstat; do
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 12 "${E[@]}" "$py" farm_run.py $c >> "$out/logs/$c.log" 2>&1
  log "$c exit $?"
done
log end
