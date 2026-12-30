#!/usr/bin/env bash
# Truth check on KITTI and the three Road Trip test routes (docs/proof/truth_kitti_rt.md). One job:
#   1. sample phase (2,000 queries per set, fixed before any result), set by set; merge; score --phase sample
#   2. rest phase, set by set; merge; score --phase full
# 8 processes x 1 GICP thread, nice 10, memory limit 5 GB each. Map-scan cache in OUTR/cache, deleted after each set
# and phase (Road Trip keyframe scans take about 1 MB each). Stops before a step if the main disk has less than 30 GB
# free or OUTR is above 18 GB. Resumable (finished chunks are skipped).
set -u
cd "$(dirname "$0")/../.."
NP=8; TH=1
OUTR=/home/leonard/git/ellipse-recog/data/work/truth_kitti_rt
LOG=$OUTR/logs
mkdir -p "$LOG"
PY=/home/leonard/git/ellipse-recog/.venv/bin/python
SETS="kgl klc rt_l1204 rt_farm rt_freeway"
say() { echo "$(date '+%F %T') $*" >> "$LOG/chain.log"; }
guard() {
  local used free
  used=$(du -s --block-size=1G "$OUTR" | cut -f1)
  free=$(df --output=avail --block-size=1G /home/leonard/git/ellipse-recog | tail -1 | tr -d ' ')
  if [ "$used" -gt 18 ] || [ "$free" -lt 30 ]; then
    say "STOP before $1: output ${used} GB, main disk free ${free} GB"
    exit 1
  fi
}
step() {   # set phase
  guard "$1 $2"
  say "begin $1 $2"
  for k in $(seq 0 $((NP - 1))); do
    scripts/tools/mem_run.sh 5 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH \
      "$PY" scripts/proof/truth_kitti_rt.py run "$1" "$2" --part "$k" --nparts "$NP" --threads "$TH" \
      >> "$LOG/run_$k.log" 2>&1 &
  done
  wait
  rm -rf "$OUTR/cache"
  say "end $1 $2 (cache deleted)"
}
say "start"
for s in $SETS; do step "$s" sample; done
nice -n 10 env -u PYTHONPATH "$PY" scripts/proof/truth_kitti_rt.py merge >> "$LOG/merge.log" 2>&1
nice -n 10 env -u PYTHONPATH "$PY" scripts/proof/truth_kitti_rt.py score --phase sample >> "$LOG/score.log" 2>&1
say "sample scored (exit $?)"
for s in $SETS; do step "$s" rest; done
nice -n 10 env -u PYTHONPATH "$PY" scripts/proof/truth_kitti_rt.py merge >> "$LOG/merge.log" 2>&1
nice -n 10 env -u PYTHONPATH "$PY" scripts/proof/truth_kitti_rt.py score --phase full >> "$LOG/score.log" 2>&1
say "full scored (exit $?)"
say "done"
