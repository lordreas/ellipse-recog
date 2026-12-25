#!/usr/bin/env bash
# Third test F (docs/final_design_f.md): loop-closure sets, block maps rebuilt one after the other, in chunks of
# 10 blocks (one shared GPU lock per chunk). Usage: chain_lc.sh kitti|mulran
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH uv run python scripts/final_f/ff.py "$@"; }
chunks() { for b in $(seq 0 10 130); do run lc "$@" --b0 $b --b1 $((b + 10)); done; }
if [ "$1" = kitti ]; then
  for s in 08 00 05 06 02; do
    run audit2f3 --data kitti --seq $s
    chunks --bench klc --seq $s --modes f3_accr
  done
else
  run audit2f3 --data mulran --seq DCC03
  chunks --bench mlc --seq DCC03 --modes f3_accr
  for s in Riverside02 KAIST03 KAIST01 KAIST02; do chunks --bench mlc --seq $s --modes f3,f3_accr; done
fi
echo CHAIN_LC_DONE $1
