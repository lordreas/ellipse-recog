#!/usr/bin/env bash
# Round 3, S2 of the agent "desc": the vote with denser corners and the 8-byte binary code (test and count) on the
# 625 km2 box (+-12.5 km around the map centre; it holds AMtown01, AMtown02 and AMvalley01).
#   bash scripts/aerial/ds_r3_s2.sh build <k>            # pieces (CPU) and map codes (GPU) of harris05_d<k>k_ow4
#   bash scripts/aerial/ds_r3_s2.sh qcodes <k> <seq...>  # query codes (GPU)
#   bash scripts/aerial/ds_r3_s2.sh vote <k> <seq...>    # votes, one job per flight under one shared lock
#   bash scripts/aerial/ds_r3_s2.sh chain <k> <seq>      # lists, code count (global and local), decisions
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
HALF=${HALF:-12500}
k=$2; DET=harris05_d${k}k_ow4; MAP=big_d_${DET}_z19; VAR=d_${DET}_z19
CODES=$WORK_ROOT/demos/aerial/desc/r3/amtown/desc/bin64_${MAP}_h${HALF}.npy
case "$1" in
  build)
    scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3_tool.py pieces --tag build-r3 --map $MAP --half $HALF \
      --size 5000 --overlap 200 --config configs/aerial/standard/single.toml --build-only > "$L/r3-pieces-$k-$HALF.log" 2>&1
    tail -n 1 "$L/r3-pieces-$k-$HALF.log"
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py mapcodes --map $MAP --half $HALF \
      > "$L/r3-mapcodes-$k-$HALF.log" 2>&1
    tail -n 1 "$L/r3-mapcodes-$k-$HALF.log" ;;
  qcodes)
    shift 2
    for s in "$@"; do
      $LOCK shared scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_r3.py qcodes --seq "$s" --det $DET \
        > "$L/r3-qcodes-$s-$k.log" 2>&1
      tail -n 1 "$L/r3-qcodes-$s-$k.log"
    done ;;
  vote)
    shift 2
    INNER=""
    for s in "$@"; do
      QF=$WORK_ROOT/demos/aerial/desc/dev/$s/qbin64_$DET.npz
      INNER+="scripts/tools/mem_run.sh 8 env DS_R3=1 $PY scripts/aerial/ds_run.py --desc-packed $CODES --desc-qfile $QF \
--seq $s --seq-det $DET --seq-cdet $DET -- --tag ds-r3-$s-${k}k-h$HALF --half $HALF --size 5000 --overlap 200 --B 512 \
--order stable --strips 0 --count-variant $VAR --piece-dirs --gpu-gb ${GPU_GB:-3} --config configs/aerial/standard/single.toml \
--map $MAP --map-dir $DET --qvariant $VAR --no-terms > $L/r3-vote-$s-$k-$HALF.log 2>&1 & "
    done
    INNER+="wait"
    $LOCK shared bash -c "$INNER"
    for s in "$@"; do grep -E "done;|Traceback|Error" "$L/r3-vote-$s-$k-$HALF.log" | head -2 | cut -c1-160; done ;;
  chain)
    s=$3; R=$s-${k}k-h$HALF; NP=$(( HALF == 12500 ? 25 : 100 ))
    P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
    {
      $P lists --seq $s --tag ds-r3-$R --run r3-$R --det $DET --npieces $NP &&
      $P rescore --seq $s --run r3-$R --code bin64 --det $DET --map $MAP --half $HALF &&
      $P rescore --seq $s --run r3-$R --code bin64 --det $DET --map $MAP --half $HALF --tag ds-r3-$R --local &&
      for r in r3-$R r3-$R-loc; do
        $P decide --seq $s --run $r --rule perq --dtag=-perq
      done
    } > "$L/r3-chain-$R.log" 2>&1
    grep -E "true in the list|past:" "$L/r3-chain-$R.log" | sed -E 's/\| two views.*\| union/| union/' | cut -c1-220 ;;
esac
