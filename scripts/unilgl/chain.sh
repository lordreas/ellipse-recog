#!/usr/bin/env bash
# UniLGL jobs of one phase, one after the other (docs/baseline_unilgl.md section 8). Every job: GPU lock of the main
# checkout (shared; one hold is one descriptor piece or one query chunk of a few minutes), 10 GB memory limit, 4
# threads (2026-12-11; 5 before), nice 10. Jobs whose output exists are skipped (the chain can be started again after a fault).
#   scripts/unilgl/chain.sh choice|dev|test [options of run_unilgl.py, e.g. --dry --limit 20 or --root choice_k255
#                                            --iscale kitti=255,mulran=1,nclt=1 --score inliers]
# Log: data/work/demos/unilgl/logs/chain_<phase><tag>.log (start, end and exit code of every job).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
py="$main/data/work/envs/unilgl/venv/bin/python"
phase="$1"; shift
extra=("$@")
logd="$main/data/work/demos/unilgl/logs"; mkdir -p "$logd"
tag="$(printf '%s' "${extra[*]:-}" | tr -c 'A-Za-z0-9=,._' '_' | cut -c1-60)"
log="$logd/chain_${phase}${tag:+_$tag}.log"
E=(env -u PYTHONPATH WORK_ROOT="$main/data/work" BOREAS_ROOT="$main/data/boreas" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4)
plan="$(mktemp)"
"$main/scripts/tools/mem_run.sh" 4 "${E[@]}" "$py" "$here/run_unilgl.py" plan --phase "$phase" "${extra[@]}" > "$plan" \
  || { echo "$(date '+%F %T') plan failed" >> "$log"; exit 1; }
echo "$(date '+%F %T') start phase $phase (${extra[*]:-}), $(wc -l < "$plan") jobs" >> "$log"
fail=0
while read -r job; do
  for try in $(seq 1 40); do
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" nice -n 10 \
      "$py" "$here/run_unilgl.py" $job "${extra[@]}" >> "$log.out" 2>&1 < /dev/null
    rc=$?
    [ "$rc" -eq 3 ] || break                      # desc: exit 3 = another piece is left
  done
  echo "$(date '+%F %T') exit $rc: $job" >> "$log"
  [ "$rc" -eq 0 ] || fail=$((fail + 1))
done < "$plan"
rm -f "$plan"
echo "$(date '+%F %T') end phase $phase: $fail failed jobs" >> "$log"
