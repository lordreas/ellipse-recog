#!/usr/bin/env bash
# Image check of a k-tuple run's list with the frozen protocol (scripts/aerial/tk_ic2.sh; tune part only).
#   NMAX=300 NS="100 300" bash scripts/aerial/tk_ic.sh <run id prefix> [ordnfa]
#   e.g. bash scripts/aerial/tk_ic.sh tk-tune-B24.8km-P5o200-k2-rel01-key-all ordnfa
# Piece runs: control by omission (-nim); the 100 km2 single map: the control map run (<prefix>-nimmap).
set -euo pipefail
cd "$(dirname "$0")/../.."
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
R=$1
ORD=${2:-}
sfx=${ORD:+-$ORD}
if [ -e "$RES/$R-g512-s0-nim.json" ]; then C=$R-g512-s0-nim; else C=$R-nimmap-g512-s0; fi
bash scripts/aerial/tk_ic2.sh "$R-g512-s0$sfx" "pc-hyp1000-$R-g512-s0$sfx.npz" "pc-hyp1000-$C$sfx.npz" \
  "$R-g512-s0.json" "$C.json"
