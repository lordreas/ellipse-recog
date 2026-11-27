#!/usr/bin/env bash
# Round 4, part A of the agent "desc" (docs/sat_desc.md section 11): the frozen round-3 variant (30,000 Harris corners
# per km2, 8-byte code, per-query tail rule 1e-7) on HKisland01, HKisland_GNSS01 (map hkisland, half 11,000 m) and the
# even VPAIR segments (map vpair, fixed box). Products in desc/r3/<area>/ (ds_r3_reg).
#   bash scripts/aerial/ds_r4_a.sh map <area> [J]      # front-end (CPU), pieces (CPU), codes (GPU)
#   bash scripts/aerial/ds_r4_a.sh queries <seq>       # query corners (CPU) and codes (GPU)
#   bash scripts/aerial/ds_r4_a.sh vote <seq> [...]    # votes under one shared lock
#   bash scripts/aerial/ds_r4_a.sh chain <seq>         # lists, code count, decision, per-query table
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
DET=harris05_d30k_ow4; MAP=big_d_${DET}_z19; VAR=d_${DET}_z19
QDET=${QDET:-$DET}; QMAX=${QMAX:-0}    # VPAIR: query corners capped at the limit of group_solve3
area_of() { case "$1" in VPAIR-even|vpair) echo vpair ;; *) echo hkisland ;; esac; }
half_args() { [ "$1" = hkisland ] && echo "--half 11000" || echo ""; }
codes_of() { [ "$1" = hkisland ] && echo "$WORK_ROOT/demos/aerial/desc/r3/hkisland/desc/bin64_${MAP}_h11000.npy" \
  || echo "$WORK_ROOT/demos/aerial/desc/r3/vpair/desc/bin64_${MAP}_box.npy"; }
case "$1" in
  map)
    A=$2; J=${3:-12}; HK=""; [ "$A" = hkisland ] && HK="--half-km 11"
    for k in $(seq 0 $((J - 1))); do
      scripts/tools/mem_run.sh 3 env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python scripts/aerial/ds_r3_tool.py front \
        --area $A $HK --detectors $DET --shard "$k/$J" > "$L/r4-front-$A-$k.log" 2>&1 &
    done
    wait
    tail -q -n 1 "$L"/r4-front-$A-0.log | cut -c1-200
    scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3_tool.py pieces --tag build-r4 --area $A $(half_args $A) \
      --map $MAP --size 5000 --overlap 200 --config configs/aerial/standard/single.toml --build-only \
      > "$L/r4-pieces-$A.log" 2>&1
    tail -n 1 "$L/r4-pieces-$A.log"
    $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py mapcodes --area $A --map $MAP $(half_args $A) \
      > "$L/r4-mapcodes-$A.log" 2>&1
    tail -n 1 "$L/r4-mapcodes-$A.log" ;;
  queries)
    s=$2
    scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_r3.py qdet --seq $s --dens 30000 --name $QDET --max-corners $QMAX > "$L/r4-qdet-$s.log" 2>&1
    tail -n 1 "$L/r4-qdet-$s.log"
    $LOCK shared scripts/tools/mem_run.sh 8 $PY scripts/aerial/ds_r3.py qcodes --seq $s --det $QDET > "$L/r4-qcodes-$s.log" 2>&1
    tail -n 1 "$L/r4-qcodes-$s.log" ;;
  vote)
    shift
    INNER=""
    for s in "$@"; do
      A=$(area_of $s)
      QF=$WORK_ROOT/demos/aerial/desc/dev/$s/qbin64_$QDET.npz
      INNER+="scripts/tools/mem_run.sh 8 env DS_R3=1 $PY scripts/aerial/ds_run.py --desc-packed $(codes_of $A) --desc-qfile $QF \
--seq $s --seq-det $QDET --seq-cdet $QDET -- --tag ds-r4-$s --area $A $(half_args $A) --size 5000 --overlap 200 --B 512 \
--order stable --strips 0 --count-variant $VAR --piece-dirs --gpu-gb ${GPU_GB:-10} --config configs/aerial/standard/single.toml \
--map $MAP --map-dir $DET --qvariant $VAR --no-terms > $L/r4-vote-$s.log 2>&1 & "
    done
    INNER+="wait"
    $LOCK shared bash -c "$INNER"
    for s in "$@"; do grep -E "done;|Traceback|Error" "$L/r4-vote-$s.log" | head -2 | cut -c1-160; done ;;
  chain)
    s=$2; A=$(area_of $s); R=r4-$s
    P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
    {
      $P lists --seq $s --tag ds-r4-$s --run $R --det $DET --qdet $QDET --npieces 0 &&
      $P rescore --seq $s --run $R --code bin64 --det $DET --qdet $QDET --map $MAP --area $A $(half_args $A) &&
      $P decide --seq $s --run $R --rule perq --dtag=-perq &&
      $P table --run $R --level 1e-7
    } > "$L/r4-chain-$s.log" 2>&1
    grep -E "true in the list|past:|^r4-" "$L/r4-chain-$s.log" | sed -E 's/\| two views.*\| union/| union/' | cut -c1-220 ;;
esac
