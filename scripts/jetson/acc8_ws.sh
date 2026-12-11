#!/usr/bin/env bash
# Workstation run times of ours with accumulation and the 8-bit table form (docs/runtime_cuda.md section 12): rows of
# chain_bench.py (tag acc8, 400 queries, 1 warm-up and 3 timed runs per query) in windows of the exclusive GPU lock (at
# most 10 minutes per hold; a row does not start after 8 minutes of its window). Before each row: vmstat 1 5, the GPU
# processes and the busiest processes (chain/acc8/<row>.check.txt). 4 processor threads (as table 10.5a), mem_run 10.
#   scripts/jetson/acc8_ws.sh [windows]     windows: kitti nclt mulran sejong n0526a n0526b (default: all, in order)
# Rows with a result file are skipped (rerun = resume).
set -uo pipefail
MAIN=${MAIN:-/home/leonard/git/ellipse-recog}
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
CH=$MAIN/data/work/demos/jetson/chain
OUT=$CH/acc8
LOG=$CH/logs/acc8.log
mkdir -p "$OUT" "$CH/logs"
cd "$HERE"
export WORK_ROOT=$MAIN/data/work BOREAS_ROOT=$MAIN/data/boreas OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 BEVPLACE_UPSTREAM=$MAIN/external/bevplace2

rows_of() {   # row name | chain_bench arguments
    case $1 in
        kitti|nclt|mulran)
            s=b1_$1
            echo "${s}_gpuh_x8_acc|ours --set $s --fe gpuh --form x8 --acc"
            echo "${s}_gpuh_f32_acc|ours --set $s --fe gpuh --form f32 --acc"
            echo "${s}_gpu_x8_acc|ours --set $s --fe gpu --form x8 --acc"
            echo "${s}_gpu_f32_acc|ours --set $s --fe gpu --form f32 --acc"
            echo "${s}_gpuh_x8|ours --set $s --fe gpuh --form x8"
            echo "${s}_bev|bev --set $s" ;;
        sejong)
            echo "b4_sejong_gpuh_x8_acc|ours --set b4_sejong --fe gpuh --form x8 --acc"
            echo "b4_sejong_gpuh_f32_acc|ours --set b4_sejong --fe gpuh --form f32 --acc"
            echo "b4_sejong_gpuh_x8|ours --set b4_sejong --fe gpuh --form x8" ;;
        n0526a)
            for st in own 100; do
                echo "b5_n0526a_${st}_gpuh_x8_acc|ours --set b5_n0526a --step $st --form x8 --acc"
                echo "b5_n0526a_${st}_gpuh_f32_acc|ours --set b5_n0526a --step $st --form f32 --acc"
            done ;;
        n0526b)
            echo "b5_n0526a_1000_gpuh_x8_acc|ours --set b5_n0526a --step 1000 --form x8 --acc"
            echo "b5_n0526a_1000_gpuh_f32_acc|ours --set b5_n0526a --step 1000 --form f32 --acc" ;;
        q_*)      # quota ablation (docs/scale_lookup.md section 15): q_<qset>_<step>; x8 always, f32 at own and 100 km
            qs=${1#q_}; st=${qs#*_}; qs=${qs%%_*}
            for f in x8 f32; do
                [ $f = f32 ] && [ "$st" != own ] && [ "$st" != 100 ] && continue
                for k in 128 256 512; do
                    [ "$st" = 1000 ] && [ $k = 512 ] && continue      # no table of 512 at 1,000 km (section 15)
                    sfx=""; [ $k != 256 ] && sfx="_q$k"
                    echo "b6_${qs}q_${st}_gpuh_${f}${sfx}|ours --set b6_${qs}q --step $st --form $f --quota $k"
                done
            done ;;
        *) echo "unknown window $1" >&2 ;;
    esac
}

idle_now() {  # 0 when the mean idle share of 3 one-second vmstat samples (after the first) is at least 75%
    vmstat 1 4 | awk 'NR > 3 {s += $15; n++} END {exit !(n && s / n >= 75)}'
}
wait_idle() { # wait_idle <seconds>: until the processor is idle or the time is over (returns 1 then)
    local t0=$(date +%s)
    until idle_now; do [ $(( $(date +%s) - t0 )) -ge "$1" ] && return 1; sleep 20; done
}

inner() {     # the rows of one window, inside the exclusive lock
    w=$1; t0=$(date +%s)
    tag=acc8; [[ $w == q_* ]] && tag=quota
    OUT=$CH/$tag; mkdir -p "$OUT"
    echo "$(date '+%F %T') window $w: lock held" >> "$LOG"
    rows_of "$w" | while IFS='|' read -r name args; do
        [ -f "$OUT/$name.jsonl" ] && continue
        if [ $(( $(date +%s) - t0 )) -gt 480 ]; then echo "$(date '+%F %T') $name: not started (window time)" >> "$LOG"; continue; fi
        wait_idle 60 || echo "$(date '+%F %T') $name: processor not idle after 60 s, row runs (see check file)" >> "$LOG"
        { echo "== $(date '+%F %T') $name"; vmstat 1 5; echo "-- GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used \
            --format=csv,noheader; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader;
          echo "-- busiest processes"; ps -eo pid,user,pcpu,etime,comm --sort=-pcpu | head -8; } > "$OUT/$name.check.txt" 2>&1
        vmstat 1 > "$OUT/$name.vmstat.txt" &                      # processor use during the row
        vp=$!
        # shellcheck disable=SC2086
        "$MAIN/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH uv run python -u scripts/jetson/chain_bench.py $args \
            --reps 3 --tag $tag < /dev/null >> "$CH/logs/${tag}_rows.log" 2>&1
        rc=$?
        kill $vp 2>/dev/null
        echo "$(date '+%F %T') $name: exit $rc" >> "$LOG"
    done
    echo "$(date '+%F %T') window $w: done after $(( $(date +%s) - t0 )) s" >> "$LOG"
}

if [ "${1:-}" = --inner ]; then inner "$2"; exit 0; fi
if [ "${1:-}" = --pre ]; then  # shared lock, 20 queries, one run each: quota tables built, kernels compiled, first check
    shift
    for w in ${*:-sejong n0526a}; do
        rows_of "$w" | while IFS='|' read -r name args; do
            # shellcheck disable=SC2086
            "$MAIN/scripts/tools/gpu_lock.sh" shared "$MAIN/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH uv run python -u \
                scripts/jetson/chain_bench.py $args --limit 20 --reps 0 --tag acc8pre < /dev/null >> "$CH/logs/acc8_pre.log" 2>&1
            echo "$(date '+%F %T') pre $name: exit $?" >> "$LOG"
        done
    done
    exit 0
fi
for w in ${*:-kitti nclt mulran sejong n0526a n0526b}; do
    # the exclusive lock first (it stops new pieces of the jobs under the shared lock), then the idle wait of each row
    echo "$(date '+%F %T') window $w: waiting for the exclusive lock" >> "$LOG"
    "$MAIN/scripts/tools/gpu_lock.sh" exclusive bash "$HERE/scripts/jetson/acc8_ws.sh" --inner "$w"
done
echo ACC8_DONE
