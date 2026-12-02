#!/usr/bin/env bash
# Jetson side: every row of the bench with tegrastats logging (no sudo). Runs ON the Jetson:
#   ssh jetson 'bash ~/ellipse-recog-bench/repo/scripts/jetson/jetson_all.sh [rows...]'
# Layout: ~/ellipse-recog-bench/{repo (src, configs, scripts), work (WORK_ROOT: maps, queries, samples), venv, bin}.
# Detached (survives a dropped link): ssh jetson 'cd ~/ellipse-recog-bench && setsid nohup bash repo/scripts/jetson/jetson_all.sh > all.log 2>&1 < /dev/null &'
# Per row: 20 s idle (power and GPU load before the row), then the row; markers in out/jetson/marks.txt.
set -uo pipefail
B=~/ellipse-recog-bench
export WORK_ROOT=$B/work CUPY_CACHE_DIR=$B/cupy_cache   # CuPy kernel cache inside the bench folder
. $B/venv/bin/activate
cd $B/repo
OUT=$WORK_ROOT/demos/jetson/out/jetson
mkdir -p $OUT
tegrastats --interval 200 --logfile $OUT/tegrastats_$(date +%H%M%S).log &
TS=$!
trap 'kill $TS 2>/dev/null' EXIT
mark() { echo "$(date +%s.%N) $*" >> $OUT/marks.txt; }
quiet() {     # once: wait for a quiet GPU (mean GR3D below 30% over 20 s), at most 15 minutes
    local t0=$(date +%s)
    while :; do
        local g=$(timeout 20 tegrastats --interval 500 | grep -o 'GR3D_FREQ [0-9]*' | awk '{s+=$2;n++} END{print int(s/n)}')
        echo "GPU load ${g}% at $(date +%T), load average $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a $OUT/quiet.txt
        [ "$g" -lt 30 ] && break
        [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "not quiet after 15 min: measuring" | tee -a $OUT/quiet.txt; break; }
    done
}
run() {       # run <name> <command...>
    local name=$1; shift
    mark "idle_start $name $(cut -d' ' -f1-3 /proc/loadavg)"
    sleep 20
    mark "start $name $(cut -d' ' -f1-3 /proc/loadavg)"
    "$@" > $OUT/$name.log 2>&1
    mark "end $name $? $(cut -d' ' -f1-3 /proc/loadavg)"
    tail -3 $OUT/$name.log
}
ROWS=${*:-"gs_tri gs_quad8 fw_tri fw_quad8 sp_ss_single sp_ss_grow sp_obj_single sp_obj_grow cpu fe"}
quiet
for r in $ROWS; do
    case $r in
        cpu)
            for c in gs_tri_cpu gs_quad8_cpu fw_tri_cpu fw_quad8_cpu sp_ss_single_cpu sp_obj_single_cpu; do
                for t in 1 8; do     # fixed subsets where a full run would take more than about 15 minutes
                    case $c-$t in fw*-1) ev=10 ;; fw*-8|gs*-1) ev=5 ;; *) ev=1 ;; esac
                    run ${c}_t$t python scripts/jetson/bench.py --row $c --threads $t --runs 3 --every $ev --tag jetson
                done
            done ;;
        fe_gs|fe_fw|fe_sp)
            run $r python scripts/jetson/frontend.py --ds ${r#fe_} --runs 3 --tag jetson ;;
        fe)
            for d in gs fw sp; do run fe_$d python scripts/jetson/frontend.py --ds $d --runs 3 --tag jetson; done ;;
        *) run $r python scripts/jetson/bench.py --row $r --runs 3 --tag jetson ;;
    esac
done
mark "done"
echo ALL_DONE
