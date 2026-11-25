#!/usr/bin/env bash
# Image check of the five 625 km2 lists of the lead's comparison table (2026-11-25 01:30; tune, single images, tail
# order, N = 100 / 300; frozen thresholds), each with its control by omission, after the processes given (GPU memory).
#   bash scripts/aerial/tk_ic625.sh <pid> [<pid> ...]
set -uo pipefail
cd "$(dirname "$0")/../.."
L=/home/leonard/git/ellipse-recog/data/work/demos/aerial/tk_logs
for p in "$@"; do tail --pid="$p" -f /dev/null; done
P=pc-hyp1000-
K2=tk-tune-B12.5km-P5-k2-rel01-key-g512-s0
run() { bash scripts/aerial/tk_ic2.sh "$@" > "$L/ic_$1.log" 2>&1; echo "$(date +%T) image check done $1" >> "$L/batch.log"; }
run tk625-ref-g512-s0-ordnfa ${P}tk-ref-B12.5km-P5-dircd12k-h25-g512-s0-ordnfa.npz \
  ${P}tk-ref-B12.5km-P5-dircd12k-h25-g512-s0-nim-ordnfa.npz pc-tune-B12.5km-P5-dircd12k-h25-g512-s0.json \
  pc-tune-B12.5km-P5-dircd12k-h25-g512-s0-nim.json
run tk625-k2-g512-s0-ordnfa ${P}$K2-ordnfa.npz ${P}$K2-nim-ordnfa.npz $K2.json $K2-nim.json
run tk625-mk2ref-g512-s0-ordnfa ${P}tk-tune-B12.5km-P5-mergedk2k3-g512-s0-ordnfa.npz \
  ${P}tk-tune-B12.5km-P5-mergedk2k3-g512-s0-nim-ordnfa.npz $K2.json $K2-nim.json
run tk625-t12-g512-s0-ordnfa ${P}tk-ky625-t12q4k-g512-s0-ordnfa.npz ${P}tk-ky625-t12q4k-g512-s0-nim-ordnfa.npz \
  ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k-g512-s0.json ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k-g512-s0-nim.json
run tk625-mk2t12-g512-s0-ordnfa ${P}tk-tune-B12.5km-P5-mergedk2t12-g512-s0-ordnfa.npz \
  ${P}tk-tune-B12.5km-P5-mergedk2t12-g512-s0-nim-ordnfa.npz $K2.json $K2-nim.json
