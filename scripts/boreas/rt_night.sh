#!/usr/bin/env bash
# Boreas Road Trip, unsupervised overnight chain (agent boreas_night, 2026-12-20). Start once, detached:
#   setsid nohup scripts/boreas/rt_night.sh > /dev/null 2>&1 &
# Safe to start again: every piece skips its output when it exists. A failed piece is logged and the chain goes on.
# Stages (priority order):
#   0  roots      drive folders: complete T9 copy first, else the NAS (links in STATE/roots)
#   O  odometry   background workers (ODO_P), GICP of every scan of every query drive, CPU only
#   1  freeway    single scan, freeway route (full map drive, 2 m keyframes; queries every 5 m of two drives), GPU
#   2  accstats   map-only statistics of the accumulation row, one per route map (first drive of the route), GPU
#   3  acc        accumulation row (ours_ufa) on every query drive (ACC_P workers), GPU; odometry first
#   (stages 1-4 run twice: the second pass retries what failed or was skipped; finished pieces are skipped)
#   4  control    farm control drives against the full freeway map, GPU
#   5  report     tables per route, direction and row: STATE/summary.md
# Log: STATE/night.log (one line per finished or failed piece); stdout of each piece: STATE/logs/.
# Smoke test: RT_NIGHT_LIMIT=<n> RT_NIGHT_OUT=<dir> RT_NIGHT_STATE=<dir> (small pieces, separate folders).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
export RT_NIGHT_OUT="${RT_NIGHT_OUT:-/media/leonard/T9/ellipse-recog/work/boreas_rt_full}"
export RT_NIGHT_STATE="${RT_NIGHT_STATE:-$main/data/work/demos/boreas_rt_full}"
state="$RT_NIGHT_STATE"; mkdir -p "$state/logs" "$state/locks" "$RT_NIGHT_OUT"
py="$main/.venv/bin/python"
ODO_P="${ODO_P:-10}"           # odometry workers (CPU only; one GICP thread each gives the most scans per core)
export RT_NIGHT_ODO_THREADS="${RT_NIGHT_ODO_THREADS:-1}"   # GICP threads per odometry worker
ACC_P="${ACC_P:-3}"            # accumulation workers on the GPU
NICE="${NICE:-5}"
export GPU_BIG="${GPU_BIG:-exclusive}"   # lock mode of the freeway-map pieces (smoke test: shared)
E=(nice -n "$NICE" env -u PYTHONPATH WORK_ROOT="$main/data/work" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
   OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2)
MR="$main/scripts/tools/mem_run.sh"
GL="$main/scripts/tools/gpu_lock.sh"
log() { echo "$(date '+%F %T') $*" >> "$state/night.log"; }
# piece <name> <command...>: run, log the exit code, never stop the chain
piece() {
  local name="$1"; shift
  local t0=$SECONDS
  "$@" >> "$state/logs/${name// /_}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then log "FAIL $name (exit $rc, $(( (SECONDS - t0) / 60 )) min; see logs/${name// /_}.log)"; fi
  return 0
}
export -f piece log
export state py main MR GL
cd "$here"

log "START chain (pid $$, ODO_P $ODO_P, ACC_P $ACC_P, limit ${RT_NIGHT_LIMIT:-0}); T9 free $(df -BG --output=avail "$RT_NIGHT_OUT" | tail -1 | tr -d ' '), internal free $(df -BG --output=avail "$main" | tail -1 | tr -d ' ')"

# 0 roots: without them nothing can run
piece roots "${E[@]}" "$py" rt_night.py roots
if [ ! -e "$state/roots.json" ]; then log "STOP: no roots.json"; exit 1; fi
"${E[@]}" "$py" rt_night.py list odo > "$state/list_odo.txt" 2>> "$state/logs/list.log"
"${E[@]}" "$py" rt_night.py list acc > "$state/list_acc.txt" 2>> "$state/logs/list.log"

# O odometry in the background (CPU only); flock per drive: a drive is never computed twice at the same time
odo_one() {
  local q="$1"
  piece "odo $q" flock "$state/locks/odo_$q.lock" "$MR" 6 "${E[@]}" "$py" rt_night.py odo "$q"
}
export -f odo_one
export E_STR="${E[*]}"
(
  xargs -P "$ODO_P" -I{} bash -c 'E=($E_STR); odo_one {}' < "$state/list_odo.txt"
  log "odometry workers ended"
) &
odo_pid=$!

acc_one() {
  local r="$1" q="$2"
  if [ "$r" = freeway ]; then mode=$GPU_BIG; mem=22; else mode=shared; mem=14; fi
  odo_one "$q"              # odometry of the drive first: waits on the drive lock or computes it
  # map-only statistics of the route's accumulation row: made by the first drive of the route, the others wait
  piece "accstats $r" flock "$state/locks/accstats_$r.lock" "$GL" $mode "$MR" $mem "${E[@]}" "$py" rt_night.py accstats "$r"
  piece "acc $r $q" "$GL" $mode "$MR" $mem "${E[@]}" "$py" rt_night.py acc "$r" "$q"
}
export -f acc_one

gpu_pass() {
  # 1 freeway, single scan (large map: exclusive GPU lock)
  piece freeway "$GL" "$GPU_BIG" "$MR" 22 "${E[@]}" "$py" rt_night.py freeway
  # 2+3 accumulation row, ACC_P drives at a time in route order (map-only statistics first, per route)
  xargs -P "$ACC_P" -L1 bash -c 'E=($E_STR); acc_one "$0" "$1"' < "$state/list_acc.txt"
  # 4 control: farm drives against the full freeway map
  piece control "$GL" "$GPU_BIG" "$MR" 22 "${E[@]}" "$py" rt_night.py control
}

gpu_pass
log "first pass ended; second pass (pieces that failed or were skipped are tried once more)"
gpu_pass

wait "$odo_pid"
# 5 report
piece report "${E[@]}" "$py" rt_night.py report
log "END chain; T9 free $(df -BG --output=avail "$RT_NIGHT_OUT" | tail -1 | tr -d ' ')"
date '+%F %T' > "$state/done.txt"
