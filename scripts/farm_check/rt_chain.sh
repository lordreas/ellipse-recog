#!/usr/bin/env bash
# Boreas Road Trip routes (docs/boreas_rt.md): one download chain and one compute chain. The compute chain waits for
# the fetched / skipped file of each route (a file test, no process wait). Done file: OUT/done.txt.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
out="$main/data/work/demos/boreas_rt"; mkdir -p "$out/logs"
py="$main/.venv/bin/python"
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work OMP_NUM_THREADS=4)
routes=(farm short glen l0806 l1204 l0718)
log() { echo "$(date '+%F %T') $*" >> "$out/logs/chain.log"; }
cd "$here"
rm -f "$out/done.txt"
(
  for r in "${routes[@]}"; do
    "$main/scripts/tools/mem_run.sh" 6 "${E[@]}" "$py" rt.py fetch $r >> "$out/logs/fetch.log" 2>&1
    log "fetch $r exit $?"
    [ -e "$out/$r/fetched.txt" ] || [ -e "$out/$r/skipped.txt" ] || echo "fetch failed" > "$out/$r/skipped.txt"
  done
) &
for r in "${routes[@]}"; do
  until [ -e "$out/$r/fetched.txt" ] || [ -e "$out/$r/skipped.txt" ]; do sleep 30; done
  if [ "$r" = farm ]; then parts=(own control); else parts=(all); fi
  for p in "${parts[@]}"; do
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 14 "${E[@]}" "$py" rt.py run $r --part $p >> "$out/logs/run_$r.log" 2>&1
    log "run $r $p exit $?"
  done
done
wait
log end
date '+%F %T' > "$out/done.txt"
