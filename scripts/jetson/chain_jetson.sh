#!/usr/bin/env bash
# Jetson side of the full-chain bench (docs/jetson_chain.md): the rows of a plan file in order, one at a time. Runs ON
# the Jetson inside ~/ellipse-recog-bench only, detached (survives a dropped link):
#   ssh jetson 'cd ~/ellipse-recog-bench && setsid nohup bash repo_chain/scripts/jetson/chain_jetson.sh \
#       work_chain/demos/jetson/chain/plan_<stage>.tsv > chain_<stage>.log 2>&1 < /dev/null &'
# Plan file: one row per line, tab separated: row name, expected memory need (GB, host and GPU together), expected
# run time (s), arguments of chain_bench.py. Per row (rules J3, J4, J7 of the brief):
# - skipped when its result file exists (resumable) or when the expected end is after the deadline (07:00);
# - load average (1 min) and GPU use (mean GR3D of tegrastats over 10 s): above 4 or above 50%: wait up to 20 minutes
#   (a check per minute), then run and mark the row "under load";
# - MemAvailable must exceed the need by 3 GB, else "does not fit" (no run); the row's own watchdog ends it below
#   1.5 GB of MemAvailable;
# - board power (VDD_IN) and GPU use of the 10 s before the row in marks.txt; tegrastats (500 ms) runs during the plan.
set -uo pipefail
B=~/ellipse-recog-bench
export WORK_ROOT=$B/work_chain CUPY_CACHE_DIR=$B/cupy_cache BEVPLACE_UPSTREAM=$B/bevplace2 OMP_NUM_THREADS=8
PLAN=$(readlink -f "${1:?plan file}")     # relative to the folder of the start, resolved before the cd
. $B/venv/bin/activate
cd $B/repo_chain
OUT=$WORK_ROOT/demos/jetson/chain/jetson
mkdir -p "$OUT"
DEADLINE=$(date -d "${CHAIN_DEADLINE:-2026-12-11 07:00}" +%s)     # end of the board window; a past time skips every row
TSLOG=$OUT/tegrastats_$(date +%Y%m%d_%H%M%S).log
tegrastats --interval 500 --logfile "$TSLOG" &
TS=$!
trap 'kill $TS 2>/dev/null' EXIT
mark() { echo "$(date +%s.%N) $*" >> "$OUT/marks.txt"; }
mark "plan $PLAN tegrastats $TSLOG pid $$"
state() {     # sets g (GR3D %), p (VDD_IN mW), l (load average 1 min), m (MemAvailable GB)
    timeout 10 tegrastats --interval 500 > "$OUT/.ts10" 2>/dev/null < /dev/null
    g=$(grep -o 'GR3D_FREQ [0-9]*' "$OUT/.ts10" | awk '{s+=$2;n++} END{print (n ? int(s/n) : -1)}')
    p=$(grep -o 'VDD_IN [0-9]*' "$OUT/.ts10" | awk '{s+=$2;n++} END{print (n ? int(s/n) : -1)}')
    l=$(cut -d' ' -f1 /proc/loadavg)
    m=$(awk '/MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo)
}
busy() { awk -v g="$g" -v l="$l" 'BEGIN{exit !(g > 50 || l > 4)}'; }
while IFS=$'\t' read -r name need est args; do
    [ -z "$name" ] && continue
    case "$name" in \#*) continue ;; esac
    if [ -f "$OUT/$name.jsonl" ]; then continue; fi
    if [ $(( $(date +%s) + ${est%.*} )) -gt "$DEADLINE" ]; then mark "skip $name deadline"; continue; fi
    state
    under=""
    t0=$(date +%s)
    while busy; do
        if [ $(( $(date +%s) - t0 )) -ge 1200 ]; then under="under_load"; break; fi
        mark "wait $name gpu $g load $l"
        sleep 50 < /dev/null
        state
    done
    if awk -v m="$m" -v n="$need" 'BEGIN{exit !(m - n < 3)}'; then
        mark "nofit $name need $need available $m"
        continue
    fi
    mark "idle $name gpu $g power $p load $l mem $m $under"
    mark "start $name"
    # shellcheck disable=SC2086
    python -u scripts/jetson/chain_bench.py --tag jetson --deadline "$DEADLINE" $args > "$OUT/$name.log" 2>&1 < /dev/null
    rc=$?
    mark "end $name rc $rc load $(cut -d' ' -f1-3 /proc/loadavg) mem $(awk '/MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo)"
    tail -n 2 "$OUT/$name.log"
done < "$PLAN"
mark "done $PLAN"
echo PLAN_DONE
