#!/usr/bin/env bash
# Round 2, item 3: STD / BTC configurations on the tuning submaps, own site and control, 4 jobs at a time.
#   scripts/spires_baselines/search.sh <tags, e.g. "g00 g01 ..."> [kinds, default "std btc"]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tags="$1"; kinds="${2:-std btc}"
jobs=()
for k in $kinds; do for t in $tags; do for f in own control; do jobs+=("$k@$t $f"); done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c '
  m="$0"; f="$1"; extra=""; [ "$f" = control ] && extra="--control"
  "'"$here"'/job.sh" "search_${m}_${f}" cpu run.py --method "$m" --split tune --cloud sub $extra > /dev/null'
echo "search done: $kinds / $tags"
