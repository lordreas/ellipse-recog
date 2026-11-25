#!/usr/bin/env bash
# The 2,460 km2 image checks in the lead's order of 02:40 (tune only): chain A = t12q4k, rank merge pairs + reference,
# then the score merge pairs + reference; chain B = rank merge pairs + t12q4k, then the score merge pairs + t12q4k.
#   bash scripts/aerial/tk_ic2460main.sh A <pid to wait for> | bash scripts/aerial/tk_ic2460main.sh B
set -uo pipefail
cd "$(dirname "$0")/../.."
L=/home/leonard/git/ellipse-recog/data/work/demos/aerial/tk_logs
P=pc-hyp1000-
K2=tk-tune-B24.8km-P5o200-k2-rel01-key-all-g512-s0
KY=ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k-g512-s0
M=tk-tune-B24.8km-P5o200-merged
ic() {     # id, list stem (without -ordnfa.npz), json stem
  bash scripts/aerial/tk_ic2.sh "$1-g512-s0-ordnfa" "${P}$2-ordnfa.npz" "${P}$2-nim-ordnfa.npz" "$3.json" "$3-nim.json" \
    > "$L/ic_$1.log" 2>&1
  echo "$(date +%T) image check done $1" >> "$L/batch.log"
}
if [ "$1" = A ]; then
  tail --pid="$2" -f /dev/null
  ic tk2460-t12 tk-ky2460-t12q4k-g512-s0 "$KY"
  ic tk2460-mrrk2k3 "${M}rrk2k3-g512-s0" "$K2"
  ic tk-tune-B24.8km-P5o200-mergedk2k3 "${M}k2k3-g512-s0" "$K2"
else
  ic tk2460-mrrk2t12 "${M}rrk2t12-g512-s0" "$K2"
  ic tk2460-mk2t12 "${M}k2t12-g512-s0" "$K2"
fi
