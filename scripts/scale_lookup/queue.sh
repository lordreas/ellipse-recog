#!/usr/bin/env bash
# Job queue of the size bench (docs/scale_lookup.md): runs the first line of the queue file until it is empty, one job at
# a time. A line: <qset> <step> <variants> [limit] [tag ("-" = none)] [lock] [extra bench arguments...]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
q="${QFILE:-$here/../../data/scale_lookup_queue.txt}"
while true; do
  line="$(head -n 1 "$q" 2>/dev/null)"
  [ -z "$line" ] && break
  sed -i '1d' "$q"
  read -r qs st vars lim tag lock extra <<< "$line"
  [ "$tag" = "-" ] && tag=""
  EXTRA="${extra:-}" "$here/drive.sh" "$qs" "$st" "$vars" "${lim:-0}" "$tag" "${lock:-shared}"
done
