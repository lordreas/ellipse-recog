#!/usr/bin/env bash
# Workstation reference of the Jetson bench: every engine row (answers and times) and the front-end samples.
#   scripts/jetson/ws_all.sh            (tag "ws"; results in WORK_ROOT/demos/jetson/out/ws/)
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
for r in gs_tri gs_quad8 fw_tri fw_quad8 sp_ss_single sp_ss_grow sp_obj_single sp_obj_grow; do
    "$H/ws_run.sh" exclusive bench.py --row $r --runs 3 --tag ws
done
for r in gs_tri_cpu gs_quad8_cpu fw_tri_cpu fw_quad8_cpu sp_ss_single_cpu sp_obj_single_cpu; do
    for t in 1 8; do
        "$H/ws_run.sh" exclusive bench.py --row $r --threads $t --runs 1 --tag ws
    done
done
for d in gs fw sp; do
    "$H/ws_run.sh" exclusive frontend.py --ds $d --runs 3 --tag ws
done
