#!/usr/bin/env bash
# Parts of plan_1000.json (docs/baseline_scale.md section 4).
#   parts1000.sh derive <method>      rows of the full parts (processor, no new descriptor)
#   parts1000.sh compute <method>     the rest (mirror images): GPU jobs under the shared lock, 3 parts per hold
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
cd "$here"
mode="$1"; m="$2"
py="$main/.venv/bin/python"; envs=(BS_PLAN=plan_1000.json OMP_NUM_THREADS=3)
if [ "$m" = egonn ]; then py="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"; envs+=(EGONN_DEVICE=cuda); fi
if [ "$mode" = derive ]; then
  nice -n 10 "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work "${envs[@]}" CUDA_VISIBLE_DEVICES= taskset -c 0-2 \
    "$main/.venv/bin/python" fullscale.py parts --method "$m" --derive-only >> "$logd/p1000_derive_$m.log" 2>&1
  echo "derive $m exit $?" >> "$logd/p1000_derive_$m.log"
  exit 0
fi
for k in $(seq 1 200); do
  cmd=("$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH WORK_ROOT=/home/leonard/git/ellipse-recog/data/work "${envs[@]}" taskset -c 0-2 "$py" fullscale.py parts --method "$m" --max 3 ${SKIP:+--skip "$SKIP"} ${UPTO:+--upto "$UPTO"})
  if [ "$m" = sc ]; then "${cmd[@]}" >> "$logd/p1000_$m.log" 2>&1; else "$main/scripts/tools/gpu_lock.sh" shared "${cmd[@]}" >> "$logd/p1000_$m.log" 2>&1; fi
  rc=$?
  if [ "$rc" != 0 ]; then echo "exit $rc" >> "$logd/p1000_$m.log"; exit "$rc"; fi
  if tail -n 1 "$logd/p1000_$m.log" | grep -q "parts done"; then break; fi
done
echo "p1000 $m end $(date)" >> "$logd/p1000_$m.log"
