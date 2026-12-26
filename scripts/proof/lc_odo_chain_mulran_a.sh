#!/usr/bin/env bash
# Experiment M32, MulRan with the repair-A odometry (docs/proof/lc_odometry_maps.md): block maps and accumulated
# queries from rel_a.npy (lc_odo.py --odo A), own queries and control queries. Step 1 (STEP=truth): check of the
# wrapper with the true poses on DCC03 (blocks 10-14, 25 queries each; map-only files of these blocks) against the
# stored rows. Step 2 (STEP=run): two lanes of sequences, each chunk of blocks under the shared GPU lock; then the table.
set -u
cd "$(dirname "$0")/../.."
W=data/work/demos/lc_odo
LOG=$W/logs
mkdir -p $LOG
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-7} env -u PYTHONPATH .venv/bin/python scripts/proof/lc_odo.py "$@"; }
note() { echo "$(date +%F_%T) $*" >> $LOG/chain_mulran_a.log; }
nblocks() { env -u PYTHONPATH .venv/bin/python -c "
import sys; sys.path.insert(0, 'scripts/lidar_benchmarks'); import data as Dm
print((Dm.dataset('mulran').n('$1') + 99) // 100)"; }
lane() {
  local s nb c
  for s in "$@"; do
    nb=$(nblocks $s)
    for ((c = 0; c < nb; c += 12)); do
      gpu run --data mulran --odo A --seq $s --b0 $c --b1 $((c + 12)) >> $LOG/runA_mulran_$s.log 2>&1 || note "run $s $c FAILED"
    done
    note "run $s done"
  done
}
if [ "${STEP:-run}" = truth ]; then
  gpu run --data mulran --odo A --seq DCC03 --truth --b0 10 --b1 14 --frames 25 >> $LOG/truthA_DCC03.log 2>&1 && note "truth run done" || note "truth run FAILED"
  env -u PYTHONPATH .venv/bin/python scripts/proof/lc_odo.py check --data mulran --odo A >> $LOG/truthA_DCC03.log 2>&1 && note "check done" || note "check FAILED"
  note TRUTH_A_DONE
  exit 0
fi
lane DCC03 KAIST01 KAIST03 &
P1=$!
lane Riverside02 KAIST02 &
P2=$!
wait $P1 $P2
env -u PYTHONPATH .venv/bin/python scripts/proof/lc_odo.py table --data mulran --odo A >> $LOG/tableA.log 2>&1 && note "table done" || note "table FAILED"
note LC_ODO_A_DONE
