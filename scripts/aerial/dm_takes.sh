#!/usr/bin/env bash
# Dims study (brief "dims"): tuple order x neighbours per anchor (query take, map take) x tolerance, true pass and
# chance pass (candidates only) for every construction.
#   bash scripts/aerial/dm_takes.sh true|chance        env: CAP (query cap, default 1024; 0 = all formed tuples, tag
#                                                       suffix c0), QMS (default "8:12 8:16 12:12 16:16 8:8"),
#                                                       FAMS (default "k3 k4 k2"), VOTES=1 (chance with the votes)
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export WORK_ROOT="${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lock=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
D="$WORK_ROOT/demos/aerial/diag"
CAP="${CAP:-1024}"; QMS="${QMS:-8:12 8:16 12:12 16:16 8:8}"; FAMS="${FAMS:-k3 k4 k2}"
suf=""; [ "$CAP" = 0 ] && suf="c0"
nv="--no-votes"; [ "${VOTES:-0}" = 1 ] && nv="--qstep 2"
run() { scripts/tools/mem_run.sh 4 "$lock" shared env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 \
          .venv/bin/python scripts/aerial/dm_study.py "$@"; }
for qm in $QMS; do
  q=${qm%:*}; m=${qm#*:}
  tag="tk_q${q}m${m}${suf}${TAGSUF:-}"
  if [ "$1" = true ]; then
    run --pass true --fams $FAMS --take "$q" --map-take "$m" --cap "$CAP" --wide --gpu-gb 0.8 --tag "$tag" \
      > "$D/dm_true_$tag.log" 2>&1
  else
    run --pass chance --fams $FAMS --take "$q" --map-take "$m" --cap "$CAP" --wide --qstep 4 $nv --blocks 0 12 24 \
      --gpu-gb 0.8 --tag "$tag" > "$D/dm_chance_$tag.log" 2>&1
  fi
done
