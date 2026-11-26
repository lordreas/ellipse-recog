#!/usr/bin/env bash
# L1 (agent "litideas"): the exhaustive pose scan, piece by piece, each chunk of pieces one shared GPU job (short
# jobs, so that an exclusive timing job can start between them). Usage:
#   bash scripts/aerial/li_scan_runs.sh <tag> <chunk size> <piece> [<piece> ...] [-- li_scan.py options]
#   bash scripts/aerial/li_scan_runs.sh c1h15 8 44 45 54 55 24 25 34 35
#   ORACLE=1 bash scripts/aerial/li_scan_runs.sh c1h15 0          # crops around the truth (evaluation only)
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=2
tag="$1"; chunk="$2"; shift 2
pieces=(); opts=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; opts=("$@"); break; fi
  pieces+=("$1"); shift
done
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
mkdir -p "$LOG"
RUN="scripts/tools/gpu_lock.sh shared nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/li_scan.py --tag $tag"
if [ "${ORACLE:-0}" = "1" ]; then
  $RUN --oracle "${opts[@]}" >> "$LOG/scan-$tag-oracle.log" 2>&1
  exit 0
fi
n=${#pieces[@]}
for ((i = 0; i < n; i += chunk)); do
  part=("${pieces[@]:i:chunk}")
  echo "$(date +%T) pieces ${part[*]}" >> "$LOG/scan-$tag.log"
  $RUN --skip-done --pieces "${part[@]}" "${opts[@]}" >> "$LOG/scan-$tag.log" 2>&1
done
