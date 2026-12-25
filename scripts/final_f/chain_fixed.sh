#!/usr/bin/env bash
# Third test F (docs/final_design_f.md): map-only steps with the object count on the maps on disk, then the answered
# queries of KITTI global localisation, MulRan across sessions, NCLT and Sejong again (single scan, accumulated).
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-7} env -u PYTHONPATH uv run python scripts/final_f/ff.py "$@"; }
for q in 00 02 05 06 08; do run fixed --data kitti --key kgl_u_$q --mode f3; done
for k in ours_u_DCC01 ours_u_Riverside01 ours_u_Sejong01; do run fixed --data mulran --key $k --mode f3; done
for q in 00 02 05 06 08; do run fixed --data kitti --key kgl_u_$q --mode f3_accr; done
for k in ours_u_DCC01 ours_u_Riverside01 ours_u_Sejong01; do run fixed --data mulran --key $k --mode f3_accr; done
run fixed --data nclt --key lm_test2 --mode f3_accr
for b in kgl mxs nclt sejong; do run queries --bench $b --method ours_uf; done
for b in kgl mxs nclt sejong; do run queries --bench $b --method ours_ufa; done
echo CHAIN_FIXED_DONE
