#!/usr/bin/env bash
# Descriptors of every missing part (fullscale.py parts), a few parts per GPU-lock hold (shared lock, 10 GB, 4 cores).
# usage: parts_all.sh <method>     (bevplace | egonn | sc)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
m="$1"
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
py="$main/.venv/bin/python"; envs=(OMP_NUM_THREADS=1); gpu=1
if [ "$m" = egonn ]; then py="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"; envs+=(EGONN_DEVICE=cuda); fi
if [ "$m" = sc ]; then envs=(OMP_NUM_THREADS=1); gpu=0; fi
cd "$here"
for k in $(seq 1 40); do
  cmd=("$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH "${envs[@]}" taskset -c 0-3 "$py" fullscale.py parts --method "$m" --max 3 ${SKIP:+--skip "$SKIP"})
  if [ "$gpu" = 1 ]; then "$main/scripts/tools/gpu_lock.sh" shared "${cmd[@]}" >> "$logd/parts_$m.log" 2>&1; else "${cmd[@]}" >> "$logd/parts_$m.log" 2>&1; fi
  rc=$?
  if [ "$rc" != 0 ]; then echo "exit $rc" >> "$logd/parts_$m.log"; exit "$rc"; fi
  if tail -n 1 "$logd/parts_$m.log" | grep -q "parts done"; then break; fi
done
echo "parts_all $m end $(date)" >> "$logd/parts_$m.log"
