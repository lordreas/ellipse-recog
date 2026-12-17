#!/usr/bin/env bash
# Run a job list (one line per job: <tag> <ev> [key=value ...]) on the given runs, 5 processes; then nothing else.
# Usage: vt_sweep.sh <jobfile> <seq> [<seq> ...]
cd "$(dirname "$0")"
jobs="$1"; shift
seqs="$*"
mkdir -p /home/leonard/git/ellipse-recog/data/work/demos/lamaria_votetime/logs
while read -r tag ev rest; do
  [ -z "$tag" ] && continue
  echo "./run_vt.sh 5 vt_run.py --seq $seqs --tag $tag --ev $ev --set $rest"
done < "$jobs" | xargs -P 5 -I{} bash -c "{} >> /home/leonard/git/ellipse-recog/data/work/demos/lamaria_votetime/logs/sweep.log 2>&1"
echo SWEEP_DONE "$jobs"
