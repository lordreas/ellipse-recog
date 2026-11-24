#!/usr/bin/env bash
# Image check of a k-tuple list with the frozen protocol (scripts/aerial/ic_protocol.sh, docs/sat_imgcheck.md section
# 12; tune part only). The image-check scripts read lists named pc-hyp1000-pc-<id>.npz and the run file
# pc-<run>.json; this script links the k-tuple files under those names (symbolic links in results/, nothing copied).
#   NMAX=1000 NS="100 300" bash scripts/aerial/tk_ic.sh <run id prefix> [ordnfa]
#   e.g. bash scripts/aerial/tk_ic.sh tk-tune-B24.8km-P5o200-k2-rel01-key ordnfa
# Piece runs: control by omission (-nim); the 100 km2 single map: the control map run (<prefix>-nimmap).
set -euo pipefail
cd "$(dirname "$0")/../.."
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
R=$1
ORD=${2:-}
sfx=${ORD:+-$ORD}
if [ -e "$RES/$R-g512-s0-nim.json" ]; then
  C=$R-g512-s0-nim
  cj=$R-g512-s0-nim
else
  C=$R-nimmap-g512-s0
  cj=$R-nimmap-g512-s0
fi
ID=$R-g512-s0$sfx
CID=$C$sfx
ln -sf "$RES/pc-hyp1000-$R-g512-s0$sfx.npz" "$RES/pc-hyp1000-pc-$ID.npz"
ln -sf "$RES/pc-hyp1000-$C$sfx.npz" "$RES/pc-hyp1000-pc-$CID.npz"
ln -sf "$RES/$R-g512-s0.json" "$RES/pc-$R-g512-s0.json"
ln -sf "$RES/$cj.json" "$RES/pc-$cj.json"
NMAX=${NMAX:-1000} NS=${NS:-100 300} bash scripts/aerial/ic_protocol.sh "$ID" "$CID"
