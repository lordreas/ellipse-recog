#!/usr/bin/env bash
# M26 corrected truth (docs/proof/truth_corrected.md): 3 processes x 2 threads; process k registers block k of
# DCC02, then of Riverside02, then of Sejong02; then merge and score. Resumable (finished chunks are skipped).
set -u
cd /home/leonard/git/ellipse-recog
LOG=/media/leonard/T9/ellipse-recog/truth_fix/logs
mkdir -p "$LOG"
run() {
  local k=$1
  for s in DCC02 Riverside02 Sejong02; do
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      uv run python scripts/proof/truth_fix.py run "$s" --part "$k" --nparts 3 >> "$LOG/run_$k.log" 2>&1
  done
}
run 0 & run 1 & run 2 &
wait
env -u PYTHONPATH uv run python scripts/proof/truth_fix.py merge > "$LOG/merge.log" 2>&1
env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python scripts/proof/truth_score.py > "$LOG/score.log" 2>&1
echo done >> "$LOG/merge.log"
