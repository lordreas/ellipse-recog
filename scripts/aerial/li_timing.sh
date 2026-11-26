#!/usr/bin/env bash
# L1 (agent "litideas"): timing of the scan with the GPU lock held exclusively (no other GPU job runs), pieces 44 and
# 0, all 204 queries; the 1 m / 1.5 deg scan, the 2 m / 2.5 deg scan and the normalised scan. Outputs go to the scan
# cache under the tags time-*; the times are in the log and in the piece files (ms_kernel, ms_query).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work OMP_NUM_THREADS=2
LOG=$WORK_ROOT/demos/aerial/cache/litideas/logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python"
scripts/tools/gpu_lock.sh exclusive bash -c "
  $M scripts/aerial/li_scan.py --tag time-c1h15 --pieces 44 0 > $LOG/timing.log 2>&1
  $M scripts/aerial/li_scan.py --tag time-c2h25 --pieces 44 0 --cell 2 --dhead 2.5 >> $LOG/timing.log 2>&1
  $M scripts/aerial/li_scan_norm.py --tag time-n1h15 --pieces 44 0 >> $LOG/timing.log 2>&1
"
grep piece "$LOG/timing.log"
