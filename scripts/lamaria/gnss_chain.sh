#!/bin/bash
# All OKVIS2-X runs of the GNSS study (docs/lamaria_gnssokvis.md) in one chain: phases in order (one jobs file each,
# lines "<sequence> <cfg> <rep>"), at most 3 runs in parallel (xargs), every run through scripts/tools/mem_run.sh
# (8 GB); after each phase the evaluation (colcfg_eval.py runs/table --study gnss). A job whose raw/done exists is
# skipped. Log: data/work/demos/lamaria_gnssokvis/chain.log; data/work/demos/lamaria_gnssokvis/phase_<name>.done per phase.
# Usage: scripts/lamaria/gnss_chain.sh <jobs file> [<jobs file> ...]
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
GNS=$MAIN/data/work/demos/lamaria_gnssokvis
LOG=$GNS/chain.log
one() {
  seq=$1; cfg=$2; rep=$3
  if [ -f "$GNS/r$rep/$seq/$cfg/raw/done" ]; then echo "$(date +%T) skip $seq $cfg r$rep"; return 0; fi
  echo "$(date +%T) start $seq $cfg r$rep"
  "$MAIN/scripts/tools/mem_run.sh" 8 "$REPO/scripts/lamaria/gnss_okvis.sh" "$seq" "$cfg" "$rep" 2>&1 | tail -1
}
export -f one
export REPO MAIN GNS
echo "$(date) chain start: phases $*" >> "$LOG"
for jobs in "$@"; do
  echo "$(date) phase $jobs" >> "$LOG"
  xargs -P 3 -L 1 bash -c 'one "$@"' _ < "$jobs" >> "$LOG" 2>&1
  echo "$(date) phase done: $jobs; evaluation" >> "$LOG"
  "$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_eval.py" runs --study gnss > "$GNS/eval_runs.log" 2>> "$GNS/eval.err"
  "$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/colcfg_eval.py" table --study gnss > /dev/null 2>> "$GNS/eval.err"
  echo "$(date) evaluation done ($jobs)" >> "$LOG"
  touch "$GNS/phase_$(basename "$jobs" .txt).done"
done
echo "$(date) chain end" >> "$LOG"
