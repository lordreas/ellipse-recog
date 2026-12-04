#!/usr/bin/env bash
# The whole map-size study (docs/lidar_benchmarks.md part D) from one command, unattended:
#   scripts/mapsize/run_all.sh          plan, every (row, query set, method, step), then report.md
#   scripts/mapsize/run_all.sh dry      the own map and a 1 km step, 20 queries per query set (proof of the launcher)
# Resumable: a finished step (its .jsonl) is skipped; a failed step (memory rule, error) writes <method>.failed with
# the exit code and marks the method's limit for that query set and row (larger steps are not run). One job at a time,
# cores 0-5 (CORES=0-3 for a daytime run), 10 GB per job (KISS-Matcher 32 GB), GPU jobs under the exclusive GPU lock of the main checkout. Logs:
# data/work/demos/mapsize/logs/<query set>_<row>_<step>_<method>.log. Output: data/work/demos/mapsize/report.md.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
OUT="$main/data/work/demos/mapsize"
logs="$OUT/logs"
mkdir -p "$logs"
W="$main/data/work/demos/spires_baselines"
PY_MAIN="$main/.venv/bin/python"
mode="${1:-full}"
cd "$here"
if [ "$mode" = dry ]; then steps="own dry1 xdry1"; lim=20; sfx=_dry; else steps="own 10 30 100 300 x10 x30 x100 x300"; lim=0; sfx=; fi
# x<km>: out-of-map run (the distractor parts of step <km> only, own map removed; docs/unified_method.md)
"$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH taskset -c "${CORES:-0-5}" "$PY_MAIN" mapsize.py plan > "$logs/plan.log" 2>&1 \
  || { echo "plan failed: $(tail -n 1 "$logs/plan.log")"; exit 1; }
for row in all car; do
  for qset in kitti00 dcc02 nclt0204; do
    for m in ${METHODS:-ours_u sc bevplace egonn std btc kiss_cpp}; do
      for st in $steps; do
        [ "$st" = own ] && [ "$row" = car ] && continue          # the own map is the same in both rows (row all)
        [ "$m" = kiss_cpp ] && [ "$st" != own ] && continue       # KISS-Matcher: own map only (protocol)
        d="$OUT/runs/${qset}_${row}/$st"
        mkdir -p "$d"
        [ -e "$d/$m$sfx.jsonl" ] && continue
        [ -e "$OUT/runs/${qset}_${row}/limit_$m$sfx" ] && [ "${st#x}" = "$st" ] && continue
        lx="$OUT/runs/${qset}_${row}/limitx_$m$sfx"; [ -e "$lx" ] && [ "${st#x}" != "$st" ] && continue
        py="$PY_MAIN"; mem=10; envs=(OMP_NUM_THREADS=4); gpu=0
        case "$m" in
          ours|ours_u|bevplace) gpu=1 ;;
          egonn) gpu=1; py="$W/env/me_gpu/bin/python"; envs+=(EGONN_DEVICE=cuda) ;;
          kiss_cpp) mem=32; envs=(OMP_NUM_THREADS=6) ;;
        esac
        log="$logs/${qset}_${row}_${st}_${m}$sfx.log"
        cmd=("$main/scripts/tools/mem_run.sh" "$mem" env -u PYTHONPATH "${envs[@]}" taskset -c "${CORES:-0-5}" "$py" mapsize.py run
             --qset "$qset" --row "$row" --step "$st" --method "$m" --limit "$lim")
        echo "$(date '+%F %T') start $qset $row $st $m" >> "$logs/run_all.log"
        if [ "$gpu" = 1 ]; then "$main/scripts/tools/gpu_lock.sh" exclusive "${cmd[@]}" > "$log" 2>&1; else "${cmd[@]}" > "$log" 2>&1; fi
        rc=$?
        if [ "$rc" != 0 ]; then
          echo "exit $rc at $st: $(grep -E 'Error|Killed|exit' "$log" | tail -n 1 | cut -c1-160)" > "$d/$m$sfx.failed"
          if [ "${st#x}" = "$st" ]; then echo "$st" > "$OUT/runs/${qset}_${row}/limit_$m$sfx"; else echo "$st" > "$lx"; fi
        fi
        echo "$(date '+%F %T') end $qset $row $st $m: exit $rc; $(tail -n 1 "$log" | cut -c1-160)" >> "$logs/run_all.log"
      done
    done
  done
done
if [ "$mode" != dry ]; then
  env -u PYTHONPATH "$PY_MAIN" mapsize.py report > "$logs/report.log" 2>&1
  echo "report: $OUT/report.md"
fi
echo "run_all $mode done $(date)"
