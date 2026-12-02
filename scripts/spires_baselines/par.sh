#!/usr/bin/env bash
# Several run.py jobs at the same time (one per line of "split cloud form acc" on stdin), P at a time.
#   echo "tune sub control acc60" | P=4 METHOD=kiss_cpp scripts/spires_baselines/par.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
xargs -P "${P:-4}" -L 1 bash -c '
  s="$0"; c="$1"; f="$2"; a="$3"; x=(); [ "$f" = control ] && x+=(--control); [ "$a" != none ] && x+=(--acc "$a")
  "'"$here"'/job.sh" "${METHOD}_${s}_${c}_${f}_${a}" cpu run.py --method "$METHOD" --split "$s" --cloud "$c" "${x[@]}" | tail -n 1'
