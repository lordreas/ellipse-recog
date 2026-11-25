#!/usr/bin/env bash
# Runs of the agent "seq" (docs/sat_seq.md; tune part only, stored hypothesis lists, no engine run, no image).
#   scripts/aerial/sq_runs.sh [stage ...]     stages: motion s0 s3 s625 (default: all)
# Every Python process runs through mem_run.sh (6 GB) with nice; results in data/work/demos/aerial/results/sq-*.
set -euo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY() { nice -n 10 scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python "$@"; }
E=scripts/aerial/sq_eval.py
S0=pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz
S3=pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa.npz
S625=pc-hyp1000-pc-tk625-t12-g512-s0-ordnfa.npz
IMG_TOL=(--tol 5 10 20 --tol-rel 0 0.05 0.1 --tol-deg 5 8)

stage_motion() { PY scripts/aerial/sq_motion.py; }

# one list: pairs at fixed gaps, windows at fixed steps, independent views (causal and delayed); oracle and image
one_list() {
  local L=$1 NAME=$2 STRIP=$3
  for MO in oracle image; do
    local TOL=(--tol 5 10 20) TOLS=(--tol 5 10 20) TOLW=(--tol 10 20)
    if [ "$MO" = image ]; then TOL=("${IMG_TOL[@]}"); TOLS=(--tol 5 10 20 --tol-rel 0 0.1); TOLW=(--tol 10 20 --tol-rel 0.1); fi
    PY $E --list "$L" --name "$NAME" --strip "$STRIP" --motion $MO --mode pair --gaps 1 2 4 8 "${TOLS[@]}"
    PY $E --list "$L" --name "$NAME" --strip "$STRIP" --motion $MO --mode pair --gaps 12 16 24 32 "${TOLS[@]}" --tag long
    PY $E --list "$L" --name "$NAME" --strip "$STRIP" --motion $MO --mode window --windows 3 5 9 3:8 3:16 5:4 9:2 \
      --N 100 300 1000 "${TOLW[@]}"
    PY $E --list "$L" --name "$NAME" --strip "$STRIP" --motion $MO --mode indep --members 1 2 3 --ov-max 0 0.1 \
      "${TOL[@]}"
    PY $E --list "$L" --name "$NAME" --strip "$STRIP" --motion $MO --mode indep --members 1 2 3 --ov-max 0 0.1 \
      --direction both "${TOL[@]}"
  done
}

stage_s0() { one_list $S0 s0-2460 0; }
stage_s3() { one_list $S3 s3-2460 3; }
stage_s625() {
  for MO in oracle image; do
    local TOL=(--tol 5 10 20)
    [ "$MO" = image ] && TOL=("${IMG_TOL[@]}")
    PY $E --list $S625 --name s0-625 --motion $MO --mode pair --gaps 1 "${TOL[@]}"
    PY $E --list $S625 --name s0-625 --motion $MO --mode indep --members 1 2 --ov-max 0 0.1 "${TOL[@]}"
    PY $E --list $S625 --name s0-625 --motion $MO --mode indep --members 1 2 --ov-max 0 0.1 --direction both "${TOL[@]}"
  done
}

# drift budget (ORACLE motion plus errors that grow with the distance): what an odometry must reach
stage_noisy() {
  for NZ in "0.01 0.5" "0.02 1" "0.05 2" "0.1 3"; do
    PY $E --list $S0 --name s0-2460 --motion noisy --noise $NZ --mode indep --members 1 2 --ov-max 0 0.1 \
      --tol 5 10 20 --tol-rel 0 0.05 0.1 --tol-deg 5 8
  done
}

for st in "${@:-motion s0 s3 s625 noisy}"; do
  for s in $st; do "stage_$s"; done
done
