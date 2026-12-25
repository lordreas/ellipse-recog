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
seqs() { case $1 in kgl) echo 00 02 05 06 08;; nclt) echo 2012-02-04 2012-03-17 2012-06-15 2012-09-28 2012-11-16 2013-02-23;; esac; }
for b in ${SETS:-kgl nclt}; do
  # one process per sequence (one GICP thread each): the NAS reads are the bottleneck, parallel reads are faster
  for s in $(seqs $b); do
    OMP_NUM_THREADS=1 GB=2.5 py odo --bench $b --odo A --seq $s >> $LOG/odoA_${b}_$s.log 2>&1 || echo "odo $b $s FAILED" &
  done
  wait
  py odo --bench $b --odo A >> $LOG/odoA_$b.log 2>&1 || { note "odo $b FAILED"; continue; }   # all cached: check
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
