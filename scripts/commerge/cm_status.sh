#!/usr/bin/env bash
# Progress of the Commerge comparison runs: rows per raw folder, the full-pass log, the MCD download log.
#   bash scripts/commerge/cm_status.sh
W=/home/leonard/git/ellipse-recog/data/work/demos/commerge
date
for d in "$W"/raw/*/; do
  printf '%-48s %6d\n' "$(basename "$d")" "$(cat "$d"/*.jsonl 2>/dev/null | wc -l)"
done
echo "--- full.log"; cat "$W/logs/full.log" 2>/dev/null
echo "--- mcd_fetch.log"; tail -2 "$W/logs/mcd_fetch.log" 2>/dev/null
uptime
