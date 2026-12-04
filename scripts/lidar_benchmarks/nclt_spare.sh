#!/usr/bin/env bash
# Spare session 2013-04-05 against 2012-01-15 (docs/nclt_diagnosis.md follow-up): run once per row.
cd "$(dirname "$0")"
export CORES=0-3 OMP_NUM_THREADS=4
q=2013-04-05
TAGS=" " LMRUN=lm_llr_frozen QSEQS=$q ./nclt_diag_chain.sh | tail -n 1
for m in ours_scanner bevplace; do
  ./job.sh "nclt_${m}_spare_own" shared xs.py run --data nclt --method "$m" --qseqs "$q" | tail -n 1
  ./job.sh "nclt_${m}_spare_control" shared xs.py run --data nclt --method "$m" --qseqs "$q" --control | tail -n 1
done
echo spare done
