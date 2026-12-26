#!/usr/bin/env bash
# Sensitivity of the engine values (docs/proof/sensitivity.md): default jobs first (one at a time), then the job list
# of `sensitivity.py jobs` in three streams (job k goes to stream k mod 3), each GPU job under the shared lock and a
# memory limit (12 GB: map-side jobs build the map triples again). Then the tables. Log: <OUT>/logs/chain.log, end
# marker "END sensitivity_chain". Jobs whose output exists are skipped by the script itself.
set -u
cd "$(dirname "$0")/../.."
OUT=/media/leonard/T9/ellipse-recog/sensitivity
LOG=$OUT/logs/chain.log
mkdir -p "$OUT/logs"
job() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 12 env -u PYTHONPATH uv run python \
          scripts/proof/sensitivity.py run --var "$1" --val "$2" --set "$3"; echo "job $1 $2 $3 exit $? $(date '+%F %T')"; }
stream() {
  local k=$1 n=0
  while read -r var val s; do
    if [ "$var" != default ] && [ $((n % 3)) -eq "$k" ]; then job "$var" "$val" "$s" < /dev/null; fi
    n=$((n + 1))
  done < "$OUT/jobs.txt"
  echo "stream $k end $(date '+%F %T')"
}
{
  echo "START $(date '+%F %T')"
  env -u PYTHONPATH uv run python scripts/proof/sensitivity.py jobs > "$OUT/jobs.txt"
  job default default nclt
  job default default mulran
  for k in 0 1 2; do stream $k > "$OUT/logs/stream_$k.log" 2>&1 & done
  wait
  tail -n 1 "$OUT"/logs/stream_*.log
  env -u PYTHONPATH uv run python scripts/proof/sensitivity.py table > "$OUT/logs/table.txt" 2>&1
  echo "table exit $?"
  echo "END sensitivity_chain $(date '+%F %T')"
} >> "$LOG" 2>&1
