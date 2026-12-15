#!/usr/bin/env bash
# SegMap jobs of one phase (docs/baseline_segmap.md section 8), processor only (no GPU lock needed: the network runs
# on the processor). Stages in order, each stage with PAR processes in parallel (default 10), every process under the
# memory watchdog (scripts/tools/mem_run.sh, 4 GB), 1 thread, nice 10:
#   S  segments of the local maps (pieces of 1,500 windows)     M  pieces merged
#   T  target segment maps                                      R  query runs (chunks of 6,000 queries)   G  run merges
# Jobs whose output exists are skipped (the chain can be started again after a fault).
#   scripts/segmap/chain.sh choice|dev|test [options of run_segmap.py, e.g. --step 1 --root choice_s1]
# Log: data/work/demos/segmap/logs/chain_<phase><tag>.log (start, end and exit code of every job).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/envs/segmap/venv/bin/python"
phase="$1"; shift
extra=("$@")
par="${PAR:-10}"
logd="$main/data/work/demos/segmap/logs"; mkdir -p "$logd"
tag="$(printf '%s' "${extra[*]:-}" | tr -c 'A-Za-z0-9=,._' '_' | cut -c1-60)"
log="$logd/chain_${phase}${tag:+_$tag}.log"
export E_MAIN="$main" E_PY="$py" E_HERE="$here" E_LOG="$log" E_EXTRA="${extra[*]:-}"
plan="$(mktemp)"
"$main/scripts/tools/mem_run.sh" 4 env -u PYTHONPATH WORK_ROOT="$main/data/work" "$py" "$here/run_segmap.py" plan \
  --phase "$phase" "${extra[@]}" > "$plan" || { echo "$(date '+%F %T') plan failed" >> "$log"; exit 1; }
echo "$(date '+%F %T') start phase $phase (${extra[*]:-}), $(wc -l < "$plan") jobs, $par in parallel" >> "$log"
job() {   # one job line without its stage letter
  "$E_MAIN/scripts/tools/mem_run.sh" 4 env -u PYTHONPATH WORK_ROOT="$E_MAIN/data/work" OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 "$E_PY" "$E_HERE/run_segmap.py" $1 $E_EXTRA \
    >> "$E_LOG.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') exit $?: $1" >> "$E_LOG"
}
export -f job
for st in S M T R G; do
  grep "^$st " "$plan" | cut -c3- | xargs -r -P "$par" -I{} bash -c 'job "$@"' _ {}
  echo "$(date '+%F %T') stage $st done" >> "$log"
done
rm -f "$plan"
fail=$(grep -c "exit [1-9]" "$log" || true)
echo "$(date '+%F %T') end phase $phase: $fail failed jobs (whole log)" >> "$log"
