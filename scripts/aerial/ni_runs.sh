#!/usr/bin/env bash
# The one held-out run of the decision without images (agent "noimg"; docs/scale_plan.md 10.24,
# docs/sat_noimg_report.md). Report part, 203 queries, 2,460 km2; triple lists with 12 query neighbours, single
# images and strips of 7, each with its not-in-map control. The thresholds are read from results/ni-thresholds.json
# (frozen from the tune part by `ni_decide.py freeze` before this run).
#   bash scripts/aerial/ni_runs.sh            # refuses to run when the statistics of the report part exist
#   FORCE=1 bash scripts/aerial/ni_runs.sh    # a re-run after a technical failure (list it in the report)
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
RES=$WORK_ROOT/demos/aerial/results
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
W=${W:-5}
L=pc-hyp1000-r3-report-B24.8km-P5o200-t12
CACHE=$WORK_ROOT/demos/aerial/cache/g2/countset_harris05_d12k_ow4_h24800.npz
[ -f "$CACHE" ] || { echo "missing map corner cache $CACHE (scripts/aerial/g2_mapcache.py)"; exit 1; }
if [ -z "${FORCE:-}" ] && ls "$RES"/g2-stats-r3-report-* >/dev/null 2>&1; then
  echo "statistics of the report part exist: the one run was made (FORCE=1 for a technical re-run)"; exit 1
fi
read -r THR0 THR3 < <(env -u PYTHONPATH uv run python -c "
import json; j = json.load(open('$RES/ni-thresholds.json'))
print(repr(j['tk2460-t12-s0-rts']['thr']), repr(j['tk2460s-t12-s3-rts']['thr']))")
EXPR=$(env -u PYTHONPATH uv run python -c "
import numpy as np; print(str(np.load('$RES/pc-hyp1000-g2-tk2460-t12-s0-rts.npz')['score2_expr']))")
echo "$(date '+%F %T') frozen thresholds: single $THR0, strips $THR3; score2 expression $EXPR"
# second geometric check of the best 300 (check2.DEFAULTS = rts), lists and controls
for q in "-s0-g512-s0:0:s0" "-s7-g512-s3:3:s3"; do
  IFS=: read -r body strip s <<< "$q"
  for c in "" "-nim"; do
    echo "$(date '+%F %T') g2_check ${L}${body}${c}-ordnfa -> r3-report-t12-${s}${c}-rts"
    OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_check.py --list "${L}${body}${c}-ordnfa" --strip "$strip" \
      --N 300 --name "r3-report-t12-${s}${c}-rts" --workers "$W" 2>&1 | grep -v '^query '
  done
  # re-scored lists (no truth read): pc-hyp1000-g2-r3-report-t12-<s>-rts.npz and -nim
  nice -n 10 $M scripts/aerial/g2_eval.py --name "r3-report-t12-${s}-rts" --N 300 --write-list "$EXPR" --no-truth
done
# the decision with the frozen thresholds; labels at the end
nice -n 10 $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-r3-report-t12-s0-rts.npz --strip 0 \
  --source "${L}-s0-g512-s0-ordnfa.npz" --thr "$THR0" --tag report-s0
nice -n 10 $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-r3-report-t12-s3-rts.npz --strip 3 \
  --source "${L}-s7-g512-s3-ordnfa.npz" --thr "$THR3" --tag report-s3
echo "$(date '+%F %T') done"
