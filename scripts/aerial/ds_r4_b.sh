#!/usr/bin/env bash
# Round 4, part B of the agent "desc" (docs/sat_desc.md section 12), on AMtown01 tune, AMtown02 and AMvalley01.
#   bash scripts/aerial/ds_r4_b.sh b1        # ORACLE count of true triples and pairs against chance (CPU, 6 jobs)
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
case "$1" in
  b1)
    for k in 12 30; do
      for s in AMtown01-tune AMtown02 AMvalley01; do
        scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_r4_b1.py --seq $s --k $k > "$L/r4-b1-$s-$k.log" 2>&1 &
      done
    done
    wait
    tail -q -n 1 "$L"/r4-b1-*.log ;;
esac
# round 6, part T: query corners with strength, then the selection count on four flights
if [ "$1" = t ]; then
  for s in AMvalley01 AMtown02 HKisland01; do
    scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_r3.py qdet --seq $s --dens 30000 --name harris05_d30k_ow4s > "$L/r6-qdet-$s.log" 2>&1
  done
  scripts/tools/mem_run.sh 6 $PY scripts/aerial/ds_r3.py qdet --seq VPAIR-even --dens 30000 --name harris05_d30k_ow4_c2144s \
    --max-corners 2144 > "$L/r6-qdet-VPAIR-even.log" 2>&1
  for s in AMvalley01 AMtown02 HKisland01 VPAIR-even; do
    scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_r6_t.py --seq $s > "$L/r6-t-$s.log" 2>&1 &
  done
  wait
  tail -q -n 1 "$L"/r6-t-*.log
fi
# round 6, part S: the vote from single corners at 625 km2, then the code count, the per-query rule and the table
if [ "$1" = s ]; then
  LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
  for s in AMvalley01 AMtown02 AMtown01-tune; do
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r6_s.py --seq $s > "$L/r6-s-$s.log" 2>&1
    tail -n 1 "$L/r6-s-$s.log"
    P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
    { $P rescore --seq $s --run r6s-$s --code bin64 --det harris05_d30k_ow4 --map big_d_harris05_d30k_ow4_z19 --half 12500 &&
      $P decide --seq $s --run r6s-$s --rule perq --dtag=-perq && $P table --run r6s-$s --level 1e-7; } > "$L/r6-s-chain-$s.log" 2>&1
    tail -n 1 "$L/r6-s-chain-$s.log"
  done
fi
