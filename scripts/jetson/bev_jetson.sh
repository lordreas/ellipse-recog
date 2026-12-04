#!/usr/bin/env bash
# Jetson side of the BEVPlace++ bench (docs/jetson_bevplace.md). Runs ON the Jetson, detached:
#   ssh jetson 'cd ~/ellipse-recog-bench && setsid nohup bash repo_bev/scripts/jetson/bev_jetson.sh > bev.log 2>&1 < /dev/null &'
# Env: TAG (result tag, default jetson), ARGS (extra arguments of bev_bench.py, e.g. --engine cpu).
# Per row: uptime and 10 s of tegrastats (GPU load, board power) before, the row with tegrastats running.
set -uo pipefail
B=~/ellipse-recog-bench
export WORK_ROOT=$B/work CUPY_CACHE_DIR=$B/cupy_cache BEVPLACE_UPSTREAM=$B/bevplace2 NVIDIA_TF32_OVERRIDE=0
. $B/venv/bin/activate
cd $B/repo_bev
OUT=$WORK_ROOT/demos/jetson/bev/out
mkdir -p $OUT
tegrastats --interval 200 --logfile $OUT/tegrastats.log &
TS=$!
trap 'kill $TS 2>/dev/null' EXIT
ROWS=${*:-bev:sub bev:scan bev:kitti ours:sub ours:scan ours:kitti}
for row in $ROWS; do
    c=${row%%:*}; s=${row##*:}
    echo "idle $c $s $(date +%s.%N) $(uptime)" >> $OUT/marks.txt
    sleep 10
    echo "start $c $s $(date +%s.%N)" >> $OUT/marks.txt
    python scripts/jetson/bev_bench.py $c --set $s --tag ${TAG:-jetson} ${ARGS:-} > $OUT/${c}_${s}_${TAG:-jetson}.log 2>&1
    echo "end $c $s $? $(date +%s.%N) $(uptime)" >> $OUT/marks.txt
done
echo finished >> $OUT/marks.txt
