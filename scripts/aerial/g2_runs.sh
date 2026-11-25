#!/usr/bin/env bash
# Second geometric check (agent geo2) of the stored tune lists, N = 300, single images and strips of 7, each with its
# not-in-map control. Variants (VARS): nore = no refit (the counts at the list pose), rt = refit without scale,
# rts = refit with scale 0.93-1.03 (the default of check2.DEFAULTS); label=prm for other parameters.
#   bash scripts/aerial/g2_runs.sh [tk2460] [N]
set -euo pipefail
SIZE=${1:-tk2460}
N=${2:-300}
VARS=${VARS:-"rts nore rt"}
W=${W:-5}
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
for v in $VARS; do
  case $v in
    nore) P="iters=0" ;;
    rt) P="s_range=1:1" ;;
    rts) P="" ;;
    *) P="${v#*=}"; v="${v%%=*}" ;;          # label=key=value,key=value
  esac
  for q in "-t12-g512-s0:0:" "s-t12-g512-s3:3:s"; do
    IFS=: read -r body strip sfx <<< "$q"
    for c in "" "-nim"; do
      lst="pc-hyp1000-pc-${SIZE}${body}${c}-ordnfa"
      name="${SIZE}${sfx}-t12-s${strip}${c}-${v}"
      echo "$(date +%T) $lst -> $name ($P)"
      OMP_NUM_THREADS=1 nice -n 10 $M scripts/aerial/g2_check.py --list "$lst" --strip "$strip" --N "$N" \
        --name "$name" --workers "$W" --prm "$P" 2>&1 | grep -v '^query '
    done
  done
done
