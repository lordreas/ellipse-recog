#!/bin/bash
# Early check of a running OKVIS2-X run: once its causal trajectory has more than <rows> rows, print the keyframe
# count, the tracking-quality counts (0 good, 1 marginal, 2 lost) and the resident memory of the process.
# Usage: scripts/lamaria/track_check.sh <sequence> <mode> [rows=3000]
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
F=$MAIN/data/work/demos/lamaria/okvis/$1/$2/raw/causal_trajectory.csv
N=${3:-3000}
until [ -f "$F" ] && [ "$(wc -l < "$F")" -gt "$N" ]; do sleep 10; done
awk -F, 'NR>1 {n++; kf+=$13; q[$14]++} END {print "rows", n, "keyframes", kf, "quality0", q[0]+0, "quality1", q[1]+0, "quality2", q[2]+0}' "$F"
ps -eo rss,args | grep "$1/$2/okvis.yaml" | grep -v grep | awk '{print $1/1048576 " GiB"}'
