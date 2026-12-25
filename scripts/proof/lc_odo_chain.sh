#!/usr/bin/env bash
# Experiment M32 (docs/proof/lc_odometry_maps.md): loop closure with block maps from odometry poses. One process at a
# time, each chunk of blocks under the shared GPU lock. 1) check of the map-only step with the true poses (KITTI 06,
# block 3, against the stored file); 2) KITTI loop closure; 3) MulRan loop closure (stored odometry); 4) tables.
set -u
cd "$(dirname "$0")/../.."
W=data/work/demos/lc_odo
LOG=$W/logs
mkdir -p $LOG
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-7} env -u PYTHONPATH .venv/bin/python scripts/proof/lc_odo.py "$@"; }
note() { echo "$(date +%F_%T) $*" >> $LOG/chain.log; }
gpu run --data kitti --seq 06 --truth --b0 3 --b1 4 --methods '' --modes f3 >> $LOG/truth_f3.log 2>&1 && note "truth f3 done" || note "truth f3 FAILED"
nblocks() { env -u PYTHONPATH .venv/bin/python -c "
import sys; sys.path.insert(0, 'scripts/lidar_benchmarks'); import data as Dm
print((Dm.dataset('$1').n('$2') + 99) // 100)"; }
for spec in kitti:06 kitti:05 kitti:08 kitti:00 kitti:02 mulran:KAIST01 mulran:KAIST02 mulran:KAIST03 mulran:DCC03 mulran:Riverside02; do
  data=${spec%%:*}; s=${spec#*:}
  [ $data = mulran ] && [ -n "${SKIP_MULRAN:-}" ] && continue
  nb=$(nblocks $data $s)
  step=${STEP:-12}
  for ((c = 0; c < nb; c += step)); do
    gpu run --data $data --seq $s --b0 $c --b1 $((c + step)) >> $LOG/run_${data}_$s.log 2>&1 || note "run $data $s $c FAILED"
  done
  note "run $data $s done"
done
env -u PYTHONPATH .venv/bin/python scripts/proof/lc_odo.py table --data kitti,mulran >> $LOG/table.log 2>&1 && note "table done" || note "table FAILED"
note LC_ODO_DONE
