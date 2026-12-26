#!/usr/bin/env bash
# Control queries of the accumulated row with repair A on KITTI loop closure, MulRan loop closure and Sejong
# (docs/final_design_f.md section 8; ff.py queries --all --controls). ODO=stored: the check (the run with the stored
# odometry against the stored control rows, ff_table.py ctlcheck); ODO=A: the run with repair A, then the tables.
# The odometry files exist (no new odometry); GPU jobs one at a time under the shared GPU lock.
set -u
cd "$(dirname "$0")/../.."
LOG=data/work/demos/final_f/logs
CL=$LOG/chain_ctl.log
ODO=${ODO:?ODO=stored|A}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
note() { echo "$(date +%F_%T) $*" >> $CL; }
py() { scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python "$@"; }
note "start $ODO"
for b in klc mlc sejong; do
  gpu scripts/final_f/ff.py queries --bench $b --method ours_ufa --all --controls --odo $ODO >> $LOG/ctl_${b}_$ODO.log 2>&1 \
    && note "controls $b $ODO done" || note "controls $b $ODO FAILED"
done
if [ $ODO = A ]; then
  py scripts/final_f/ff_table.py odoa --sets klc,mlc,sejong >> $LOG/ctl_table.log 2>&1 && note "odoa done" || note "odoa FAILED"
fi
py scripts/final_f/ff_table.py ctlcheck --sets klc,mlc,sejong >> $LOG/ctl_table.log 2>&1 && note "ctlcheck done" || note "ctlcheck FAILED"
note "CHAIN_CTL_DONE $ODO"
