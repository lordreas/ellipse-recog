#!/usr/bin/env bash
# Second part of docs/scale_limits.md (2026-11-21): runs with the final code from a source snapshot (SNAP, a folder with
# src/ and scripts/ of the commit and links to data, configs, external, docs).
#   ids: GPU methods on Glen Shields validation and the freeway with the layout load and the sparse triples table,
#        against ref2-gpu-* (the same defaults, the load of before)
#   e500: the 2,060-query sample with the defaults, against limits-e500 (count_local on, the load of before)
#   all5bu: every pack of the joint map with v3_quat_nb_q8 and ours_gpu_tri_comb (the new cross-dataset reference)
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
: "${SNAP:?SNAP must name the source snapshot}"
SRC="$SNAP" scripts/limits/runs.sh gs-validation:ref2-id-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8,v3_quat_nb_q
SNAP="$SNAP" CONFIG="" scripts/limits/cross_run.sh joint:e500 ref2-e500 "gs-val fw@20 cc venman@4 d2@4" \
  "v3_quat_nb_q8 v3_quat_nb_q" 14
SNAP="$SNAP" CONFIG="" scripts/limits/cross_run.sh joint:all5bu ref2-cross-all5bu "gs-val gs-test fw cc venman d2" \
  "v3_quat_nb_q8 ours_gpu_tri_comb" 12
SRC="$SNAP" scripts/limits/runs.sh fw:ref2-id-fw:limits/limits_fw.toml:ours_gpu_tri_comb,v3_quat_nb_q8
