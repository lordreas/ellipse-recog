#!/usr/bin/env bash
# Boreas Road Trip, second chain (addendum of 2026-12-16, 21:00): every remaining drive, new scans to the T9 only.
# Starts when the first chain has written OUT/done.txt (file test). One download chain and one compute chain; the
# compute chain runs one query drive per GPU-lock hold, then the route summary. Done file: OUT/done2.txt.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
out="$main/data/work/demos/boreas_rt"; mkdir -p "$out/logs"
py="$main/.venv/bin/python"
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work OMP_NUM_THREADS=4 RT_NEW_ROOT=T9)
routes=(l1204 l0718 farm_more short_more l0806_more glen_more)
log() { echo "$(date '+%F %T') $*" >> "$out/logs/chain2.log"; }
cd "$here"
until [ -e "$out/done.txt" ]; do sleep 60; done
rm -f "$out/done2.txt" "$out/l1204/skipped.txt" "$out/l0718/skipped.txt"
log start
(
  for r in "${routes[@]}"; do
    "$main/scripts/tools/mem_run.sh" 6 "${E[@]}" "$py" rt.py fetch2 $r >> "$out/logs/fetch2.log" 2>&1
    log "fetch2 $r exit $?"
    [ -e "$out/$r/fetched.txt" ] || [ -e "$out/$r/skipped.txt" ] || echo "fetch failed" > "$out/$r/skipped.txt"
  done
) &
for r in "${routes[@]}"; do
  until [ -e "$out/$r/fetched.txt" ] || [ -e "$out/$r/skipped.txt" ]; do sleep 30; done
  if [ -e "$out/$r/fetched.txt" ]; then
    for q in $("$py" -c "import json; print(' '.join(json.load(open('$out/$r/fetched.txt'))['fetched']))"); do
      "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 14 "${E[@]}" "$py" rt.py run $r --second --drives $q >> "$out/logs/run2_$r.log" 2>&1
      log "run $r $q exit $?"
    done
  fi
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 14 "${E[@]}" "$py" rt.py run $r --second >> "$out/logs/run2_$r.log" 2>&1
  log "run $r summary exit $?"
done
wait
log end
date '+%F %T' > "$out/done2.txt"
