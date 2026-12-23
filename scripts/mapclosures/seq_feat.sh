#!/usr/bin/env bash
# Features of both forms (development and test) of one test set, one sequence at a time: copy the sequence's scans from
# the NAS to the T9 (only if at least MIN_FREE GB are free before the copy: the copy size + 40 GB; else the jobs read
# the NAS directly), compute every feature job of that sequence (M, Q, then G of run_mc.py plan), delete the copy.
#   scripts/mapclosures/seq_feat.sh nclt           NCLT (sessions of about 7 GB; MIN_FREE default 50)
#   MIN_FREE=75 scripts/mapclosures/seq_feat.sh sejong   Sejong01, Sejong02 (about 30 GB each)
set -uo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/mapclosures/venv/bin/python"
C="${MC_CACHE:-/media/leonard/T9/ellipse-recog/mapclosures}"
set_="${1:-nclt}"
data=$([ "$set_" = nclt ] && echo nclt || echo mulran)
mode=$([ "$set_" = nclt ] && echo nclt || echo mulran)
L="$main/data/work/demos/mapclosures/logs/${set_}_feat.log"
export E_MAIN="$main" E_PY="$py" E_LOG="$L" E_MEM="${MEM:-2.6}"
job() {
  "$E_MAIN/scripts/tools/mem_run.sh" "$E_MEM" env -u PYTHONPATH WORK_ROOT="$E_MAIN/data/work" OMP_NUM_THREADS=1 \
    nice -n 10 "$E_PY" "$E_MAIN/scripts/mapclosures/run_mc.py" $1 >> "$E_LOG.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') exit $?: $1" >> "$E_LOG"
}
export -f job
plan="$(mktemp)"
for ph in dev test; do for f in native same; do
  env -u PYTHONPATH "$py" "$main/scripts/mapclosures/run_mc.py" plan --phase $ph --form $f --sets "$set_"
done; done | grep -E "^[MQG] .*--data $data" | sort -u > "$plan"
for s in $(grep -o -- "--seq [A-Za-z0-9-]*" "$plan" | awk '{print $2}' | sort -u); do
  free=$(df --output=avail -BG /media/leonard/T9 | tail -1 | tr -dc 0-9)
  if [ "$free" -ge "${MIN_FREE:-50}" ]; then
    "$main/scripts/mapclosures/mirror.sh" "$mode" "$s" >> "$L" 2>&1
  else
    echo "$(date '+%F %T') $s: T9 free ${free} GB, reading the NAS" >> "$L"
  fi
  for st in M Q G; do
    grep "^$st .*--seq $s " "$plan" | cut -c3- | xargs -r -P "${PAR:-3}" -I{} bash -c 'job "$@"' _ {}
  done
  rm -rf "$C/scans/$data/$s" && echo "$(date '+%F %T') $s copy deleted" >> "$L"
done
rm -f "$plan"
echo "$(date '+%F %T') end: $(grep -c 'exit [1-9]' "$L") failed jobs" >> "$L"
