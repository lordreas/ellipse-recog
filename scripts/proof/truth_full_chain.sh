#!/usr/bin/env bash
# Full corrections (docs/proof/truth_check_nclt_rt.md, 2026-12-30): every own query of the Road Trip summer loops,
# then of NCLT 2012-11-16, then of the other five NCLT test sessions. Same procedure and quality test as the
# samples. 8 processes x 1 GICP thread, nice 10. Each set: run (resumable; finished chunks are skipped), merge,
# export of the corrected truth file. Scan cache on the main disk; stops before a set if the cache is above 60 GB or
# the main disk has less than 25 GB free; deletes the scan cache at the end (results kept).
set -u
cd "$(dirname "$0")/../.."
NP=8; TH=1
OUT=/media/leonard/T9/ellipse-recog/truth_check_20261229
CACHE=/home/leonard/git/ellipse-recog/data/work/truth_full/cache
LOG=$OUT/logs
mkdir -p "$LOG" "$CACHE"
PY=/home/leonard/git/ellipse-recog/.venv/bin/python
SETS="full_rt_l0806 full_rt_l0718 full_nclt_2012-11-16 full_nclt_2012-02-04 full_nclt_2012-03-17 full_nclt_2012-06-15 full_nclt_2012-09-28 full_nclt_2013-02-23"
echo "$(date '+%F %T') start" >> "$LOG/full_chain.log"
for s in $SETS; do
  used=$(du -s --block-size=1G "$CACHE" | cut -f1)
  free=$(df --output=avail --block-size=1G /home/leonard/git/ellipse-recog | tail -1 | tr -d ' ')
  if [ "$used" -gt 60 ] || [ "$free" -lt 25 ]; then
    echo "$(date '+%F %T') STOP before $s: cache ${used} GB, main disk free ${free} GB" >> "$LOG/full_chain.log"
    break
  fi
  echo "$(date '+%F %T') begin $s" >> "$LOG/full_chain.log"
  for k in $(seq 0 $((NP - 1))); do
    scripts/tools/mem_run.sh 5 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH TRUTH_CACHE="$CACHE" \
      "$PY" scripts/proof/truth_check.py run "$s" --part "$k" --nparts "$NP" --threads "$TH" >> "$LOG/full_$k.log" 2>&1 &
  done
  wait
  env -u PYTHONPATH nice -n 10 "$PY" scripts/proof/truth_check.py merge >> "$LOG/full_merge.log" 2>&1
  env -u PYTHONPATH nice -n 10 "$PY" scripts/proof/truth_check.py export >> "$LOG/full_merge.log" 2>&1
  echo "$(date '+%F %T') end $s" >> "$LOG/full_chain.log"
done
rm -rf "$CACHE"
echo "$(date '+%F %T') done (scan cache deleted)" >> "$LOG/full_chain.log"
