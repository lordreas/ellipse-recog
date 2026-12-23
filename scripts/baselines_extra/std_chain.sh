#!/usr/bin/env bash
# STD on Sejong01 -> Sejong02 and the other-place control DCC02 -> Sejong01 (every 10th query), map in shards.
set -uo pipefail
main=/home/leonard/git/ellipse-recog
cd "$main"
LOG=/media/leonard/T9/ellipse-recog/baselines_extra/logs
mkdir -p "$LOG"
S=${SHARDS:-5}
run() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=1 WORK_ROOT=$main/data/work taskset -c ${CORE:-7} .venv/bin/python scripts/baselines_extra/std_sejong.py run --shards $S "$@"; }
run --qseq DCC02 --qstride 10 --tag _ctlSejong01 >> "$LOG/std_sejong.log" 2>&1; echo "$(date '+%F %T') control exit $?" >> "$LOG/std_chain.log"
run --qseq Sejong02 >> "$LOG/std_sejong.log" 2>&1; echo "$(date '+%F %T') own exit $?" >> "$LOG/std_chain.log"
