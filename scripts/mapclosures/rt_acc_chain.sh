#!/usr/bin/env bash
# Road Trip rows with several scans per query (rt_acc.py): same-data maps and every same-data piece, then native maps and native pieces
# in the route order of rt_acc.ORDER until BUDGET_H hours (default 6) after the native stage started; then both
# evaluations. PAR processes (default 4), each under scripts/tools/mem_run.sh (MEM GB, default 4), 1 thread, nice 10.
set -uo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/mapclosures/venv/bin/python"
L="$main/data/work/demos/mapclosures/logs/rt_acc_chain.log"; mkdir -p "$(dirname "$L")"
export E_MAIN="$main" E_PY="$py" E_LOG="$L" E_MEM="${MEM:-4}"
job() {
  if [ -f "$E_LOG.deadline" ] && [ "$(date +%s)" -gt "$(cat "$E_LOG.deadline")" ]; then
    echo "$(date '+%F %T') skipped (budget): $1" >> "$E_LOG"; return
  fi
  "$E_MAIN/scripts/tools/mem_run.sh" "$E_MEM" env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 "$E_PY" \
    "$E_MAIN/scripts/mapclosures/rt_acc.py" $1 >> "$E_LOG.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') exit $?: $1" >> "$E_LOG"
}
export -f job
echo "$(date '+%F %T') start" >> "$L"
rm -f "$L.deadline"
for r in l0718 freeway farm short l0806 l1204 glen; do echo "smap $r"; done | xargs -r -P "${PAR:-4}" -I{} bash -c 'job "$@"' _ {}
"$py" "$main/scripts/mapclosures/rt_acc.py" list 2>/dev/null | awk '{print "same", $2, $3}' \
  | xargs -r -P "${PAR:-4}" -I{} bash -c 'job "$@"' _ {}
echo "$(date '+%F %T') same done" >> "$L"
echo $(( $(date +%s) + ${BUDGET_H:-6} * 3600 )) > "$L.deadline"
# native: map of a route, then its drives; routes one after the other in the brief's order
for r in l0718 freeway farm short l0806 l1204 glen; do
  job "nmap $r"
  "$py" "$main/scripts/mapclosures/rt_acc.py" list 2>/dev/null | awk -v r="$r" '$1==r {print "native", $2, $3}' \
    | xargs -r -P "${PAR:-4}" -I{} bash -c 'job "$@"' _ {}
done
echo "$(date '+%F %T') native done" >> "$L"
"$py" "$main/scripts/mapclosures/rt_acc.py" eval same >> "$L.out" 2>&1
"$py" "$main/scripts/mapclosures/rt_acc.py" eval samesm >> "$L.out" 2>&1
"$py" "$main/scripts/mapclosures/rt_acc.py" eval native >> "$L.out" 2>&1
echo "$(date '+%F %T') end: $(grep -c 'exit [1-9]' "$L") failed jobs" >> "$L"
