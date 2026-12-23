#!/usr/bin/env bash
# GPU part of the calibration measurement (docs/calibration.md): experiment 2 runs, then the map views with votes
# (experiment 8). One shared-lock job per set (each well under 30 minutes), one after the other; memory below 8 GB.
set -u
cd "$(dirname "$0")"
T=../tools
run() { "$T/gpu_lock.sh" shared env -u PYTHONPATH OMP_NUM_THREADS=3 "$T/mem_run.sh" 8 uv run python hard.py "$@"; }
for s in kgl mxs nclt sejong klc mlc rt_farm rt_short rt_l0806 rt_l1204 rt_l0718 rt_glen; do
  echo "== run $s $(date +%H:%M)"; run run --set "$s" 2>&1 | grep -v Warn
done
for s in kgl mxs nclt sejong klc mlc rt_farm rt_short rt_l0806 rt_l1204 rt_l0718 rt_glen; do
  echo "== views $s $(date +%H:%M)"; run views --set "$s" --n 1000 2>&1 | grep -v Warn
done
echo "== done $(date +%H:%M)"
