#!/usr/bin/env bash
# Truth check NCLT and Road Trip summer loops (docs/proof/truth_check_nclt_rt.md).
# Usage: [NP=8 TH=1] truth_check_chain.sh SET [SET ...]
#   SET: nclt rt_l0718 rt_l0806 mulran_DCC02 mulran_Riverside02 mulran_Sejong02 full_rt_l0718 full_rt_l0806
# NP processes x TH GICP threads (at most 8 threads; samples were run with NP=4 TH=2, the rest with NP=8 TH=1).
# Process k registers block k of every SET in turn; then merge. Resumable (finished chunks are skipped) as long as
# NP stays the same for a SET.
set -u
cd "$(dirname "$0")/../.."
NP=${NP:-8}; TH=${TH:-1}
OUT=/media/leonard/T9/ellipse-recog/truth_check_20261229
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/home/leonard/git/ellipse-recog/.venv/bin/python
run() {
  local k=$1; shift
  for s in "$@"; do
    scripts/tools/mem_run.sh 5 env -u PYTHONPATH OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH \
      "$PY" scripts/proof/truth_check.py run "$s" --part "$k" --nparts "$NP" --threads "$TH" >> "$LOG/run_$k.log" 2>&1
  done
}
for k in $(seq 0 $((NP - 1))); do run "$k" "$@" & done
wait
env -u PYTHONPATH "$PY" scripts/proof/truth_check.py merge >> "$LOG/merge.log" 2>&1
echo "done $*" >> "$LOG/merge.log"
