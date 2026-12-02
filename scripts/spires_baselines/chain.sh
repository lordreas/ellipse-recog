#!/usr/bin/env bash
# Runs of one split for a list of methods, both clouds, own site and control, one after the other.
#   scripts/spires_baselines/chain.sh <split> <cpu|shared|exclusive> <method> [method ...]
# PY / OMP_NUM_THREADS are passed on to job.sh (separate environments of EgoNN and KISS-Matcher).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
split="$1"; mode="$2"; shift 2
clouds="${CLOUDS:-sub scan}"
for m in "$@"; do
  for cloud in $clouds; do
    for form in own control; do
      extra=(); [ "$form" = control ] && extra=(--control)
      "$here/job.sh" "${m}_${split}_${cloud}_${form}" "$mode" run.py --method "$m" --split "$split" --cloud "$cloud" "${extra[@]}" | tail -n 1
    done
  done
done
