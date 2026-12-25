#!/usr/bin/env bash
# Step 9 of the review fixes (docs/final_design_f.md section 8): the accumulated row of the car sets again with
# repair A, every stored query (not only the answered ones), KITTI first, then NCLT. Odometry first (CPU and NAS reads,
# no GPU lock), then the queries under the shared GPU lock, one GPU job at a time. Run times of these rows are not
# clean (other agents use the GPU).
set -u
cd "$(dirname "$0")/../.."
LOG=data/work/demos/final_f/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py() { scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python scripts/final_f/ff.py "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python scripts/final_f/ff.py "$@"; }
note() { echo "$(date +%F_%T) $*" >> $LOG/chain_odoA.log; }
for b in ${SETS:-kgl nclt}; do
  py odo --bench $b --odo A >> $LOG/odoA_$b.log 2>&1 || { note "odo $b FAILED"; continue; }
  note "odo $b done"
  gpu queries --bench $b --method ours_ufa --all --odo A >> $LOG/qA_$b.log 2>&1 && note "queries $b done" || note "queries $b FAILED"
  if [ $b = kgl ]; then                        # KITTI loop closure: the same odometry files (kitti_lc/kf/<seq>/rel_a.npy)
    for s in 08 00 05 06 02; do
      for c in $(seq 0 10 130); do
        gpu lc --bench klc --seq $s --modes '' --methods ours_ufa --all --odo A --b0 $c --b1 $((c + 10)) >> $LOG/qA_klc.log 2>&1 \
          || note "lc klc $s $c FAILED"
      done
    done
    note "lc klc done"
  fi
done
note CHAIN_ODOA_DONE
