#!/usr/bin/env bash
# Per-query tables, merges and the C3 summary of the given pairs (map:query ...).
#   bash scripts/commerge/cm_c3merge.sh venman_V-01:venman_V-02 venman_V-02:venman_V-03
set -euo pipefail
cd "$(dirname "$0")/../.."
LOGS=/home/leonard/git/ellipse-recog/data/work/demos/commerge/logs
for p in "$@"; do
  m=${p%%:*}; q=${p##*:}
  env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py table --map "$m" --query "$q" > "$LOGS/table_${m}_${q}.log" 2>&1
  scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_merge.py --map "$m" --query "$q" \
    > "$LOGS/merge_${m}_${q}.log" 2>&1
done
env -u PYTHONPATH uv run --no-sync python scripts/commerge/cm_report_c3.py --pairs "$@"
