#!/usr/bin/env bash
# The shift test (docs/scale_limits.md item 3): Glen Shields validation on the map moved by 0, 250 and 1,000 km, per
# method with count_local (_cl) and with the reference count and its centre pinned (_pin); query by query against the
# run on the map in place (scripts/limits/compare.py; results also in $WORK_ROOT/demos/limits/tables/shift_*.json).
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}"
T="$WORK_ROOT/demos/limits/tables"
mkdir -p "$T"
for m in ours_gpu_tri_comb v3_quat_nb_q8 ours_cpu_v3; do
  for v in cl pin; do
    env -u PYTHONPATH uv run python scripts/limits/compare.py "limits-shift-s0/gs-val:${m}_$v" \
      "limits-shift-s250/gs-val:${m}_$v" "limits-shift-s1000/gs-val:${m}_$v" --list 4 --json "$T/shift_${m}_$v.json"
  done
done
