#!/usr/bin/env bash
# Ablations of docs/proof/ablations_final.md, group B: jobs "<var> <set>" (arguments or stdin), one at a time, each
# under the shared GPU lock of the main checkout and a 12 GB memory limit; "time:<var> <set>" runs the timing pass
# under the exclusive lock. Then the tables. Log: data/work/ablations_final/logs/chain.log.
set -u
WT="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
OUT=$WT/data/work/ablations_final
mkdir -p "$OUT/logs"
py() { env -u PYTHONPATH PYTHONPATH="$WT/src" nice -n 10 "$M/.venv/bin/python" "$WT/scripts/proof/ablations_final.py" "$@"; }
cd "$WT"
{
  echo "START $(date '+%F %T')"
  while read -r var s; do
    [ -z "$var" ] && continue
    if [[ "$var" == time:* ]]; then
      "$M/scripts/tools/gpu_lock.sh" exclusive "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH PYTHONPATH="$WT/src" \
        nice -n 10 "$M/.venv/bin/python" "$WT/scripts/proof/ablations_final.py" time --var "${var#time:}" --set "$s" < /dev/null
    else
      "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH PYTHONPATH="$WT/src" \
        nice -n 10 "$M/.venv/bin/python" "$WT/scripts/proof/ablations_final.py" run --var "$var" --set "$s" < /dev/null
    fi
    echo "job $var $s exit $? $(date '+%F %T')"
  done
  py table > "$OUT/logs/table.txt" 2>&1
  echo "table exit $?"
  echo "END ablations_chain $(date '+%F %T')"
} >> "$OUT/logs/chain.log" 2>&1
