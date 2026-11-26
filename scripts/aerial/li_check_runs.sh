#!/usr/bin/env bash
# L1 (agent "litideas"): the second geometric check (g2_check.py, unchanged, check2.DEFAULTS) on the best 300 local
# maxima of the scan (in-map list and its control), then the evaluation (li_eval.py g2: order by score2 = lsd, tail
# rule 1e-3 from the other half, frozen tail rule, and the frozen threshold 88.574 of the decision without images).
# Usage: bash scripts/aerial/li_check_runs.sh <scan tag> <area> [workers]
#   bash scripts/aerial/li_check_runs.sh c1h15 a100
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=1
tag="$1"; area="$2"; W="${3:-1}"
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
M="nice -n 10 scripts/tools/mem_run.sh 9 env -u PYTHONPATH uv run python"
for kind in "" "-nim"; do
  $M scripts/aerial/g2_check.py --list "li-scan-$tag-$area-s0$kind" --strip 0 --N 300 \
     --name "li-scan-$tag-$area-s0$kind-rts" --workers "$W" > "$LOG/check-$tag-$area$kind.log" 2>&1
done
$M scripts/aerial/li_eval.py g2 --name "li-scan-$tag-$area-s0-rts" > "$LOG/check-eval-$tag-$area.log" 2>&1
