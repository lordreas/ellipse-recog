#!/usr/bin/env bash
# M4 of the hash levels (brief "levels"): the cross-dataset joint map (all5bu, 65 km, 5 datasets) with level 2 alone and
# level 2 first with the level-1 fallback, on a sample of every pack (the reference ref2-cross-all5bu holds every
# query; the comparison joins by query).
#   bash scripts/limits/lv_m4.sh "<methods>" [run id]
set -uo pipefail
cd "$(dirname "$0")/../.."
M=${1:-"ours_gpu_tri_comb_lv2a3c4k ours_gpu_tri_comb_lv2f3c4k"}
ID=${2:-lv-cross-all5bu}
CONFIG=configs/limits/lv_gs.toml scripts/limits/cross_run.sh joint:all5bu "$ID" \
  "gs-val@2 gs-test@20 fw@80 cc venman@5 d2@4" "$M" 4
