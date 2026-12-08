#!/usr/bin/env bash
# The 1,000 km step after the Argoverse 2 batches (docs/baseline_scale.md section 4): plan, parts, ours parts, runs.
# usage: chain1000.sh <pid of av2_all.sh to wait for>
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"
out="$main/data/work/demos/baseline_scale"
cd "$here"
log() { echo "$(date '+%F %T') $*" >> "$logd/chain1000.log"; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
log "start"
cp "$out/plan_1000.json" "$out/plan_1000_316.json"
"$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=$main/data/work CUDA_VISIBLE_DEVICES= \
  "$main/.venv/bin/python" plan1000.py extend >> "$logd/chain1000.log" 2>&1 || { log "extend failed"; exit 1; }
"$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=$main/data/work CUDA_VISIBLE_DEVICES= \
  "$main/.venv/bin/python" plan1000.py split >> "$logd/chain1000.log" 2>&1 || { log "split failed"; exit 1; }
log "plan extended"
for m in sc bevplace; do ./parts1000.sh derive "$m"; done
./parts1000.sh compute sc
./parts1000.sh compute bevplace
log "parts sc bevplace done"
./ours1000c.sh "dcc02 nclt0204 kitti00"
log "ours parts done"
mkdir -p "$out/runs1000/316"
for f in "$out"/runs1000/*_all_bevplace.* "$out"/runs1000/*_all_sc.*; do [ -e "$f" ] && mv "$f" "$out/runs1000/316/"; done
./run1000.sh "bevplace sc" "kitti00 dcc02 nclt0204"
"$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH BS_PLAN=plan_1000.json CUDA_VISIBLE_DEVICES= \
  "$main/.venv/bin/python" report.py > "$logd/report1000.log" 2>&1
log "end"
