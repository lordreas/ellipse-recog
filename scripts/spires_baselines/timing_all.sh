#!/usr/bin/env bash
# Round 2, item 5: idle timings, one process at a time (docs/spires_baselines.md section 2.5).
# Waits (once, up to 3 h) until the 1-minute load average is below 1 and no other job of ours runs, then times every
# row: graphics-processor rows under the exclusive lock, processor rows under the shared lock (no GPU job of another
# agent runs at the same time with an exclusive request waiting... the shared lock only keeps GPU users ordered).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
log="$main/data/work/demos/spires_baselines/logs/timing_all.log"
start=$(date +%s)
while :; do
  l1=$(cut -d' ' -f1 /proc/loadavg)
  ours=$(pgrep -fc "python[0-9.]* [^ ]*(run.py --method|bev_finetune.py|egonn_finetune.py|prepare.py)" || true)
  if awk "BEGIN{exit !($l1 < 1.0)}" && [ "$ours" = 0 ]; then break; fi
  if [ $(( $(date +%s) - start )) -gt ${WAIT_S:-10800} ]; then echo "busy after 3 h: load $l1, our jobs $ours; measuring anyway" >> "$log"; break; fi
  sleep 60
done
echo "start $(date) load $(cat /proc/loadavg)" >> "$log"
T() { "$here/job.sh" "timing_$1" "$2" timing.py "${@:3}" >> "$log" 2>&1; }
export OMP_NUM_THREADS=8
if [ "${BASE_ONLY:-0}" != 1 ]; then          # BASE_ONLY=1: the baseline rows again (first pass under others' load)
T submap cpu submap
T ours_sub exclusive ours --cloud sub
T ours_scan exclusive ours --cloud scan
T ours_sub_grow exclusive ours --cloud sub --grow
T ours_scan_grow exclusive ours --cloud scan --grow
fi
for c in sub scan; do
  T "sc_$c" cpu base --method sc --cloud "$c"
  NATIVE_BEST_STD=g22 T "std_$c" cpu base --method std@s3 --cloud "$c"
  T "btc_$c" cpu base --method btc@g03 --cloud "$c"
  T "kiss_cpp_$c" cpu base --method kiss_cpp --cloud "$c"
  T "bevplace_$c" exclusive base --method bevplace --cloud "$c"
  if [ -x "$main/data/work/demos/spires_baselines/env/me_gpu/bin/python" ]; then
    PY="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python" EGONN_DEVICE=cuda T "egonn_$c" exclusive base --method egonn_gpu --cloud "$c"
  else
    PY="$main/data/work/demos/spires_baselines/env/me/bin/python" T "egonn_$c" cpu base --method egonn --cloud "$c"
  fi
done
T sc_acc cpu base --method sc --acc acc60 --cloud sub
T bevplace_acc exclusive base --method bevplace --acc dense10 --cloud sub
T kiss_cpp_acc cpu base --method kiss_cpp --acc dense20 --cloud sub
T summary cpu summary
echo "end $(date) load $(cat /proc/loadavg)" >> "$log"
