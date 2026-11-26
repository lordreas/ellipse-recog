#!/usr/bin/env bash
# L1 variant (agent "litideas"): the scan with the count normalised by its local chance (li_scan_norm.py), piece by
# piece, each chunk one shared GPU job. Usage as li_scan_runs.sh:
#   bash scripts/aerial/li_scan_norm_runs.sh n1h15 8 44 45 54 55 24 25 34 35
#   ORACLE=1 bash scripts/aerial/li_scan_norm_runs.sh n1h15 0
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=2
tag="$1"; chunk="$2"; shift 2
pieces=("$@")
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
mkdir -p "$LOG"
RUN="scripts/tools/gpu_lock.sh shared nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/li_scan_norm.py --tag $tag"
if [ "${ORACLE:-0}" = "1" ]; then
  $RUN --oracle >> "$LOG/scan-$tag-oracle.log" 2>&1
  exit 0
fi
n=${#pieces[@]}
for ((i = 0; i < n; i += chunk)); do
  part=("${pieces[@]:i:chunk}")
  echo "$(date +%T) pieces ${part[*]}" >> "$LOG/scan-$tag.log"
  $RUN --skip-done --pieces "${part[@]}" >> "$LOG/scan-$tag.log" 2>&1
done
