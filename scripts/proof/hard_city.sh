#!/usr/bin/env bash
# Hard out-of-map queries on the Road Trip city route (docs/proof/hard_city_route.md): single scan, then the
# accumulated query (odometry A), in shared GPU jobs of 6 drives each; first the sample of 1,000 (plan), then every
# query within 5 m of the map route (--all); then the table. Memory below 8 GB.
set -u
cd "$(dirname "$0")/../.."
T=scripts/tools
run() { "$T/gpu_lock.sh" shared env -u PYTHONPATH OMP_NUM_THREADS=2 "$T/mem_run.sh" 8 uv run python scripts/proof/hard_city.py "$@"; }
mapfile -t D < <(env -u PYTHONPATH uv run python scripts/proof/hard_city.py drives)
for flag in "" --all; do
  for mode in single acc; do
    for ((i = 0; i < ${#D[@]}; i += 6)); do
      g=$(IFS=,; echo "${D[*]:i:6}")
      echo "== $mode $flag $g $(date +%H:%M)"; run "$mode" $flag --drives "$g" 2>&1 | grep -v Warn
    done
  done
done
echo "== table $(date +%H:%M)"
env -u PYTHONPATH OMP_NUM_THREADS=2 "$T/mem_run.sh" 8 uv run python scripts/proof/hard_city.py table 2>&1 | grep -v Warn | tail -3
echo "== done $(date +%H:%M)"
