#!/usr/bin/env bash
# Image check: the frozen RoMa second stage (n3 > 16) on the acceptances of the frozen gradient rule for the long lists
# of a pieces run (each N of NS with the N = 100 thresholds unchanged), and on the look-alike of every control query at
# the largest N.   bash scripts/aerial/ic_roma_h1000.sh <run id s0> <run id s3>
#   e.g.  bash scripts/aerial/ic_roma_h1000.sh tune-B24.8km-P5o200-dir-g512-s0 tune-B24.8km-P5o200-dir-g512-s3
# Environment: TAG (score tag, default gpu05), MODE (default thrall100), NS (default "100 300").
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=${TAG:-gpu05}; MODE=${MODE:-thrall100}; NS=${NS:-100 300}
NMAX=$(echo $NS | awk '{print $NF}')
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
D=/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/roma
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/logs
sets=()
for id in "$@"; do
  st=${id##*-}
  # pair names must be unique per hypothesis file (the matcher skips pairs whose output exists): a run key in front
  # (PFX; the first run, tune-B24.8km-P5o200-dir-g512, was matched without it)
  key=${PFX-$(echo "${id%-s?}" | tr -cd '[:alnum:]')}
  ctl=${CTRL:-$id-nim}                                   # the control list (CTRL: its id, if not <id>-nim)
  for n in $NS; do
    sets+=(--set "${key}a${n}${st}" "ic-h1000-$id-$TAG-mean_z-$MODE-n$n.csv" "ic-scores-h1000-$id-$TAG.npz" accepted 1)
    sets+=(--set "${key}c${n}${st}" "ic-h1000-$ctl-$TAG-mean_z-$MODE-n$n.csv" "ic-scores-h1000-$ctl-$TAG.npz" accepted 0)
  done
  sets+=(--set "${key}n${NMAX}${st}" "ic-h1000-$ctl-$TAG-mean_z-$MODE-n$NMAX.csv" "ic-scores-h1000-$ctl-$TAG.npz" chosen 0)
done
tag="_h1000_${1%-s0}"
OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_roma_prep.py \
  --tag "$tag" "${sets[@]}"
nice -n 10 /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env OMP_NUM_THREADS=1 \
  /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/ic_roma_pairs.py \
  "$D/pairs$tag.txt" "$D/out" 5000 6 > "$LOG/roma$tag.log" 2>&1
tail -1 "$LOG/roma$tag.log"
OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_roma_eval.py \
  --tag "$tag" --apply n3 16
