#!/usr/bin/env bash
# Step 9 of the review fixes (docs/final_design_f.md section 8), second chain: the accumulated row of MulRan loop
# closure (mlc), MulRan across sessions (mxs) and Sejong again with repair A, every stored query (form of
# chain_odoA.sh, which runs KITTI and NCLT). Odometry first (CPU and NAS reads, no GPU lock): one process per sequence
# with one GICP thread, at most 4 at a time, shortest sequence first. Riverside02 is read by mlc (lc.odometry, whole
# drive, mulran_lc/kf) and by mxs (xs.odometry_at, mulran_xs/kf): the two runs start together so that the second
# reads the scans from the page cache. A set's queries start under the shared GPU lock as soon as all its sequences
# have their odometry. Run times of these rows are not clean (other agents use the GPU).
set -u
cd "$(dirname "$0")/../.."
LOG=data/work/demos/final_f/logs
CL=$LOG/chain_odoA_mulran.log
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py() { scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python scripts/final_f/ff.py "$@"; }
note() { echo "$(date +%F_%T) $*" >> $CL; }
GL=data/work/locks/chain_odoA_mulran.lock   # this chain's GPU jobs one at a time (the shared lock admits several)
gpu() { flock $GL scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh ${GB:-5} env -u PYTHONPATH .venv/bin/python scripts/final_f/ff.py "$@"; }
declare -A PID=() RC=()
odo() {     # start the odometry of bench:sequence in the background
  local b=${1%%:*} s=${1#*:}
  OMP_NUM_THREADS=1 GB=2.5 py odo --bench $b --odo A --seq $s >> $LOG/odoA_${b}_$s.log 2>&1 &
  PID[$1]=$!
  note "odo $1 started"
}
end() {     # wait for the odometry of bench:sequence (explicit pid: the status is kept after the exit)
  wait ${PID[$1]}; RC[$1]=$?
  [ ${RC[$1]} -eq 0 ] && note "odo $1 finished" || note "odo $1 FAILED (rc ${RC[$1]})"
}
ok() { local j; for j in "$@"; do [ ${RC[$j]} -eq 0 ] || return 1; done; }

stage() {   # GPU stage of one set (its odometry is complete); runs in the background
  local b=$1
  py odo --bench $b --odo A >> $LOG/odoA_$b.log 2>&1 || { note "odo $b FAILED"; return; }   # all cached: check
  note "odo $b done"
  if [ $b = mlc ]; then                        # loop closure: block maps rebuilt, 10 blocks per GPU job
    for s in DCC03 Riverside02 KAIST01 KAIST03 KAIST02; do
      for c in $(seq 0 10 80); do
        gpu lc --bench mlc --seq $s --modes '' --methods ours_ufa --all --odo A --b0 $c --b1 $((c + 10)) >> $LOG/qA_mlc.log 2>&1 \
          || note "lc mlc $s $c FAILED"
      done
    done
    note "lc mlc done"
  else
    gpu queries --bench $b --method ours_ufa --all --odo A >> $LOG/qA_$b.log 2>&1 && note "queries $b done" || note "queries $b FAILED"
  fi
}

# shortest first, 4 processes (scans: DCC03 7,409, DCC02 7,477, Riverside02 8,097 x 2, KAIST01 8,138, KAIST03 8,563,
# KAIST02 8,865, Sejong02 27,411); the first four are of about equal length, each next one takes a freed place
note "chain start"
odo mlc:DCC03; odo mxs:DCC02; odo mlc:Riverside02; odo mxs:Riverside02
end mlc:DCC03;       odo mlc:KAIST01
end mxs:DCC02;       odo mlc:KAIST03
end mlc:Riverside02; odo mlc:KAIST02
end mxs:Riverside02; odo sejong:Sejong02
SP=()
if ok mxs:DCC02 mxs:Riverside02; then stage mxs & SP+=($!); else note "odo mxs incomplete: no queries"; fi
end mlc:KAIST01; end mlc:KAIST03; end mlc:KAIST02
if ok mlc:DCC03 mlc:Riverside02 mlc:KAIST01 mlc:KAIST03 mlc:KAIST02; then stage mlc & SP+=($!); else note "odo mlc incomplete: no lc"; fi
end sejong:Sejong02
if ok sejong:Sejong02; then stage sejong & SP+=($!); else note "odo sejong incomplete: no queries"; fi
for p in "${SP[@]}"; do wait $p; done
note CHAIN_ODOA_MULRAN_DONE
