#!/bin/bash
# All OKVIS2-X runs of the comparison with the colleague's configuration (docs/lamaria_colcfg.md) in one chain:
# phases in order (one jobs file each, lines "<sequence> <cfg> <rep>"); at most 3 runs in parallel (xargs), every run
# through scripts/tools/mem_run.sh (8 GB); after each phase the evaluation (eval/*.json, tables.md).
# Usage: scripts/lamaria/colcfg_chain.sh [--wait-done <raw dir> ...] -- <jobs file> [<jobs file> ...]
#   --wait-done: raw folders of runs started by an earlier chain; the phases start only when each has raw/done or its
#   okvis.log has not changed for 3 h (file test, no process search; OKVIS writes a progress line only every 10%, which
#   can take more than 30 min). While waiting, the jobs of --fill <jobs file> run one at a time (one free slot).
# A job whose raw/done exists is skipped. Log: data/work/demos/lamaria_colcfg/chain.log
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
COL=$MAIN/data/work/demos/lamaria_colcfg
LOG=$COL/chain.log
WAIT=()
if [ "$1" = --wait-done ]; then
  shift
  while [ "$1" != -- ] && [ "$1" != --fill ]; do WAIT+=("$1"); shift; done
fi
FILL=
if [ "$1" = --fill ]; then FILL=$2; shift 2; fi
[ "$1" = -- ] && shift
one() {
  seq=$1; cfg=$2; rep=$3
  if [ -f "$COL/r$rep/$seq/$cfg/raw/done" ]; then echo "$(date +%T) skip $seq $cfg r$rep"; return 0; fi
  echo "$(date +%T) start $seq $cfg r$rep"
  "$MAIN/scripts/tools/mem_run.sh" 8 "$REPO/scripts/lamaria/colcfg_okvis.sh" "$seq" "$cfg" "$rep" 2>&1 | tail -1
}
export -f one
export REPO MAIN COL
echo "$(date) chain start: wait ${#WAIT[@]}; phases $*" >> "$LOG"
if [ -n "$FILL" ]; then
  echo "$(date) fill (one at a time) $FILL" >> "$LOG"
  xargs -P 1 -L 1 bash -c 'one "$@"' _ < "$FILL" >> "$LOG" 2>&1
fi
for d in "${WAIT[@]}"; do
  while [ ! -f "$d/done" ] && [ $(( $(date +%s) - $(stat -c %Y "$d/okvis.log") )) -lt 10800 ]; do sleep 60; done
  echo "$(date +%T) earlier run ended: $d" >> "$LOG"
done
for jobs in "$@"; do
  echo "$(date) phase $jobs" >> "$LOG"
  xargs -P 3 -L 1 bash -c 'one "$@"' _ < "$jobs" >> "$LOG" 2>&1
  echo "$(date) phase done: $jobs; evaluation" >> "$LOG"
  "$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_eval.py" runs --cfgs C1 C2 C3 C4 > /dev/null 2>> "$COL/eval.err"
  "$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_eval.py" table > /dev/null 2>> "$COL/eval.err"
  echo "$(date) evaluation done ($jobs)" >> "$LOG"
done
echo "$(date) chain end" >> "$LOG"
