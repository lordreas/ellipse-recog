#!/usr/bin/env bash
# Argoverse 2 batches (docs/baseline_scale.md section 4): per sequence fetch the sweeps (48 streams), write the parts
# (Scan Context and BEVPlace++ global descriptors with mirror images; our landmarks in 4 processes: the front-end of
# U with the NCLT values uses the GPU for its top view, so they run under the shared lock), check,
# delete the raw sweeps. The fetch of the next sequence runs beside the parts of the current one.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
py="$main/.venv/bin/python"
run() { nice -n 5 "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1 "$@"; }
seqs=$(ls "$main/data/work/demos/baseline_scale/av2/seq" | sed 's/.npz//' | while read x; do
  grep -q " $x done$" "$logd/av2_all.log" 2>/dev/null || echo "$x"; done)          # sequences not done yet
fetch() { run CUDA_VISIBLE_DEVICES= "$py" av2.py fetch --seq "$1" --threads 48 >> "$logd/av2_fetch.log" 2>&1; }
prev=""
for s in $seqs; do
  if [ -n "$prev" ]; then wait "$fpid"; else fetch "$s"; fi
  nxt=$(echo "$seqs" | grep -A1 -x "$s" | tail -n 1)
  if [ "$nxt" != "$s" ]; then fetch "$nxt" & fpid=$!; else fpid=""; fi
  avail=$(df --output=avail -BG /media/leonard/T9 | tail -n 1 | tr -dc 0-9); int=$(df --output=avail -BG "$main/data" | tail -n 1 | tr -dc 0-9)
  if [ "$avail" -lt 30 ] || [ "$int" -lt 45 ]; then echo "$(date +%T) stop: T9 $avail GB, internal $int GB free" >> "$logd/av2_all.log"; break; fi
  pids=()
  run CUDA_VISIBLE_DEVICES= taskset -c 8 "$py" av2parts.py sc --seq "$s" >> "$logd/av2_parts.log" 2>&1 & pids+=($!)
  for k in 0 1 2 3; do
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1 \
      taskset -c $((9 + k)) "$py" av2parts.py extract --seq "$s" --k $k --n 4 >> "$logd/av2_parts.log" 2>&1 & pids+=($!)
  done
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1 \
    taskset -c 13 "$py" av2parts.py bev --seq "$s" >> "$logd/av2_parts.log" 2>&1
  for p in "${pids[@]}"; do wait "$p"; done
  if run "$py" av2parts.py check --seq "$s" >> "$logd/av2_parts.log" 2>&1; then
    run CUDA_VISIBLE_DEVICES= "$py" av2.py drop --seq "$s"
    echo "$(date '+%F %T') $s done" >> "$logd/av2_all.log"
  else
    echo "$(date '+%F %T') $s check failed (raw kept)" >> "$logd/av2_all.log"
  fi
  prev="$s"
done
[ -n "${fpid:-}" ] && wait "$fpid"
echo "av2_all end $(date)" >> "$logd/av2_all.log"
