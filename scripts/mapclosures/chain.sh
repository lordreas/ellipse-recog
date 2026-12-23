#!/usr/bin/env bash
# MapClosures jobs of one phase (docs/baseline_mapclosures.md), processor only. Stages in order, each with PAR
# processes in parallel (default 3), every process under scripts/tools/mem_run.sh (MEM GB, default 2.6), 1 thread,
# nice 10:  M map features   Q query-feature pieces   G merges   R query runs.
# Jobs whose output exists are skipped (the chain can be started again after a fault).
#   scripts/mapclosures/chain.sh dev|test --form native|same
# STAGES="M Q G" computes the features only (then the scan copies can be deleted before the runs).
# Log: data/work/demos/mapclosures/logs/chain_<phase>_<form>.log (start, end and exit code of every job).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/mapclosures/venv/bin/python"
phase="$1"; shift
extra=("$@")
par="${PAR:-3}"
mem="${MEM:-2.6}"
logd="$main/data/work/demos/mapclosures/logs"; mkdir -p "$logd"
tag="$(printf '%s' "${extra[*]:-}" | tr -c 'A-Za-z0-9=,._' '_' | cut -c1-60)"
log="$logd/chain_${phase}${tag:+_$tag}.log"
export E_MAIN="$main" E_PY="$py" E_HERE="$here" E_LOG="$log" E_MEM="$mem"
plan="$(mktemp)"
"$main/scripts/tools/mem_run.sh" 4 env -u PYTHONPATH WORK_ROOT="$main/data/work" "$py" "$here/run_mc.py" plan \
  --phase "$phase" "${extra[@]}" > "$plan" || { echo "$(date '+%F %T') plan failed" >> "$log"; exit 1; }
echo "$(date '+%F %T') start phase $phase (${extra[*]:-}), $(wc -l < "$plan") jobs, $par in parallel" >> "$log"
job() {   # one job line without its stage letter
  "$E_MAIN/scripts/tools/mem_run.sh" "$E_MEM" env -u PYTHONPATH WORK_ROOT="$E_MAIN/data/work" OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 "$E_PY" "$E_HERE/run_mc.py" $1 \
    >> "$E_LOG.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') exit $?: $1" >> "$E_LOG"
}
export -f job
for st in ${STAGES:-M Q G R}; do   # STAGES="M Q G": features only (no scoring)
  grep "^$st " "$plan" | cut -c3- | xargs -r -P "$par" -I{} bash -c 'job "$@"' _ {}
  echo "$(date '+%F %T') stage $st done" >> "$log"
done
rm -f "$plan"
fail=$(grep -c "exit [1-9]" "$log" || true)
echo "$(date '+%F %T') end phase $phase: $fail failed jobs (whole log)" >> "$log"
