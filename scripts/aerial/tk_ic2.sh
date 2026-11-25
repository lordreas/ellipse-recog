#!/usr/bin/env bash
# Image check of any hypothesis list with the frozen protocol (the steps of scripts/aerial/ic_protocol.sh,
# docs/sat_imgcheck.md section 12; tune part only). The image-check scripts read lists named
# results/pc-hyp1000-pc-<id>.npz and find the truth and the geometry through results/pc-<id without -ordnfa>.json and
# .csv (the run of the queries, same query order); this script makes those names as symbolic links (nothing copied).
# The GPU scores of a list are computed once (ic_runs_gpu.sh); a rerun reuses them.
#   NS="100 300" NMAX=300 bash scripts/aerial/tk_ic2.sh <id> <list> <control list> <run json> <control run json>
#   <id> ends in -s0-ordnfa; lists and json files are names in results/ (the .csv next to each json is linked too).
# NMAX = 300 scores the first 300 hypotheses: the counts at N = 100 and 300 are those of NMAX = 1,000.
set -euo pipefail
cd "$(dirname "$0")/../.."
RES=/home/leonard/git/ellipse-recog/data/work/demos/aerial/results
ID=$1; LIST=$2; CLIST=$3; JS=$4; CJS=$5
CID=${ID%-ordnfa}-nim-ordnfa
ln -sf "$RES/$LIST" "$RES/pc-hyp1000-pc-$ID.npz"
ln -sf "$RES/$CLIST" "$RES/pc-hyp1000-pc-$CID.npz"
ln -sf "$RES/$JS" "$RES/pc-${ID%-ordnfa}.json"
ln -sf "$RES/$CJS" "$RES/pc-${CID%-ordnfa}.json"
ln -sf "$RES/${JS%.json}.csv" "$RES/pc-${ID%-ordnfa}.csv"
ln -sf "$RES/${CJS%.json}.csv" "$RES/pc-${CID%-ordnfa}.csv"
NMAX=${NMAX:-300}; NS=${NS:-100 300}
for x in "$ID" "$CID"; do
  if [ ! -e "$RES/ic-scores-h1000-$x-gpu05.npz" ]; then
    bash scripts/aerial/ic_runs_gpu.sh gpu05 "$NMAX" "hyp1000-pc-$x"
  fi
done
TAG=gpu05 NS="$NS" MODES="all100" bash scripts/aerial/ic_transfer.sh "h1000-$ID" "h1000-$CID"
CTRL="$CID" TAG=gpu05 NS="$NS" bash scripts/aerial/ic_roma_h1000.sh "$ID"
IC_NS="$NS" env -u PYTHONPATH uv run python scripts/aerial/ic_protocol.py "$ID" "$CID"
