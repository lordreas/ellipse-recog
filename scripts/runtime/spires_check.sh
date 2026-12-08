#!/usr/bin/env bash
# Oxford Spires tuning check of the corner step on the GPU (docs/runtime_cuda.md section 10): the chain of
# scripts/spires/runtime_cuda.py from the clouds, 1 s submaps, objects + top-view corners, list of 50, the frozen rule
# r3_C, member room 65,536; variant C (OpenCV corners, the stored detector) against Cg (corners on the GPU; the maps
# of docs/jetson_bevplace.md part 3, built with the same detector). Own site and both control shifts. Tuning sites only.
set -uo pipefail
cd "$(dirname "$0")/../.."
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export SPIRES_ROOT="$main/data/datasets/oxford_spires"
for v in ${VARIANTS:-C Cg}; do
  for sh in 0 1 2; do
    scripts/runtime/run.sh shared "spires_${v}_shift${sh}" scripts/spires/runtime_cuda.py chain --cloud sub --variant "$v" \
        --groups 50 --lmrule r3_C --member-cap 65536 --limit 0 --reps 0 --map-shift "$sh" --tag _rt
  done
done
