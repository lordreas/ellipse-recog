#!/usr/bin/env bash
# L1 extra (agent "litideas"): the second check on the union of the hash list (300) and the scan list (300).
# Usage: bash scripts/aerial/li_union_runs.sh <scan tag> <area> [workers]
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
tag="$1"; area="$2"; W="${3:-1}"
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
M="nice -n 10 scripts/tools/mem_run.sh 9 env -u PYTHONPATH uv run python"
$M scripts/aerial/li_union.py --tag "$tag" --area "$area" > "$LOG/union-$tag-$area.log" 2>&1
for kind in "" "-nim"; do
  $M scripts/aerial/g2_check.py --list "li-union-$tag-$area-s0$kind" --strip 0 --N 600 \
     --name "li-union-$tag-$area-s0$kind-rts" --workers "$W" >> "$LOG/union-$tag-$area.log" 2>&1
done
for n in 300 600; do      # N = 300: the hash list alone (must give the reference 178 / 139)
  $M scripts/aerial/li_eval.py g2 --name "li-union-$tag-$area-s0-rts" --N $n >> "$LOG/union-eval-$tag-$area.log" 2>&1
done
grep -v Warn "$LOG/union-eval-$tag-$area.log"
