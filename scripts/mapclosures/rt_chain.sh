#!/usr/bin/env bash
# MapClosures Road Trip runs (rt_mc.py): maps of every route, then every query drive; PAR processes (default 3),
# each under scripts/tools/mem_run.sh (MEM GB, default 3), 1 thread, nice 10. Existing outputs are skipped.
set -uo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/mapclosures/venv/bin/python"
L="$main/data/work/demos/mapclosures/logs/rt_chain.log"; mkdir -p "$(dirname "$L")"
export E_MAIN="$main" E_PY="$py" E_LOG="$L" E_MEM="${MEM:-3}"
job() {
  "$E_MAIN/scripts/tools/mem_run.sh" "$E_MEM" env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 "$E_PY" \
    "$E_MAIN/scripts/mapclosures/rt_mc.py" $1 >> "$E_LOG.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') exit $?: $1" >> "$E_LOG"
}
export -f job
echo "$(date '+%F %T') start" >> "$L"
for r in short glen l0806 l1204 farm l0718 freeway; do echo "map $r"; done | xargs -r -P "${PAR:-3}" -I{} bash -c 'job "$@"' _ {}
"$py" "$main/scripts/mapclosures/rt_mc.py" list 2>/dev/null | awk '{print "query", $1, $2, $3}' \
  | xargs -r -P "${PAR:-3}" -I{} bash -c 'job "$@"' _ {}
echo "$(date '+%F %T') end: $(grep -c 'exit [1-9]' "$L") failed jobs" >> "$L"
