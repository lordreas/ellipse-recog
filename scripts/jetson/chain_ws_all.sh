#!/usr/bin/env bash
# Workstation reference runs of the full-chain bench (docs/jetson_chain.md): every row of blocks 1 and 2 whose map
# needs less than 4 GB of GPU memory (shared lock), one run per query (--reps 0: answers, landmarks, memory; the times
# of these runs are not reported), with the list of files each row opens (CHAIN_FILELOG). One process per row.
#   scripts/jetson/chain_ws_all.sh [b1] [b2]
set -uo pipefail
cd "$(dirname "$0")/../.."
export CHAIN_FILELOG=1
r() { scripts/jetson/chain_ws.sh ws_all chain_bench.py "$@" --reps 0 --tag ws > /dev/null || echo "row failed: $*"; }
for blk in ${*:-b1 b2}; do
    case $blk in
        b1)
            for s in b1_nclt b1_kitti b1_mulran; do
                for fe in gpuh gpu; do
                    for form in x8 f32; do
                        r ours --set $s --fe $fe --form $form
                        r ours --set $s --fe $fe --form $form --acc
                    done
                done
                r bev --set $s
                r sc --set $s
            done ;;
        b2)
            for st in own; do for f in none x8 x16 f32; do r ours --set b2_n0526 --step $st --form $f; done; done
            for st in own 100; do for f in none x8 x16 f32; do r ours --set b2_k13 --step $st --form $f; done; done
            for f in none x8 x16 f32; do r ours --set b2_n0526 --step j100 --form $f; done
            # jm300 f32 needs 3.9 GB of GPU memory for the map alone: its reference is the stored row (chain16)
            for f in none x8 x16; do r ours --set b2_n0526 --step jm300 --form $f; done ;;
    esac
done
echo WS_ALL_DONE
