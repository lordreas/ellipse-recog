#!/usr/bin/env bash
# Round 8, part A of the agent "desc" (docs/sat_desc.md section 16): tighter tolerances of the 8-byte-code tuple
# variant (30,000 corners per km2, 625 km2), one at a time, on every 5th query of AMtown01 tune, AMtown02, AMvalley01
# (the subset of rounds 6-7). Config variants of configs/aerial/standard/single.toml in configs/aerial/ds/r8_<name>.toml.
#   bash scripts/aerial/ds_r8.sh <name> [<name> ...]      names: base h15 h10 h075 d7 d5 b3 b2 c25 r15 combo
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
export DS_EVERY=5
L=$WORK_ROOT/demos/aerial/desc/logs
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 .venv/bin/python"
DET=harris05_d30k_ow4; MAP=big_d_${DET}_z19; VAR=d_${DET}_z19
CODES=$WORK_ROOT/demos/aerial/desc/r3/amtown/desc/bin64_${MAP}_h12500.npy
SEQS=${SEQS:-"AMvalley01 AMtown02 AMtown01-tune"}
cfg() {   # name -> config file with one change
  local n=$1 f=configs/aerial/ds/r8_$1.toml
  cp configs/aerial/standard/single.toml $f
  case $n in
    h15) sed -i 's/^hash_radius = 2.5/hash_radius = 1.5/' $f ;;
    h10) sed -i 's/^hash_radius = 2.5/hash_radius = 1.0/' $f ;;
    h075) sed -i 's/^hash_radius = 2.5/hash_radius = 0.75/' $f ;;
    d7) sed -i 's/^dir_filter_deg = 10.0/dir_filter_deg = 7.0/' $f ;;
    d5) sed -i 's/^dir_filter_deg = 10.0/dir_filter_deg = 5.0/' $f ;;
    b3) sed -i 's/^vote_cell = 5.0/vote_cell = 3.0/; s/^vote_angle_deg = 10.0/vote_angle_deg = 6.0/' $f ;;
    b2) sed -i 's/^vote_cell = 5.0/vote_cell = 2.0/; s/^vote_angle_deg = 10.0/vote_angle_deg = 4.0/' $f ;;
    combo) [ -n "${COMBO_SED:-}" ] && sed -i "$COMBO_SED" $f ;;
  esac
  echo $f
}
for n in "$@"; do
  VTAG=$n; EXTRA=""; RC=0
  [ $n = c25 ] && EXTRA="--desc-thr 0.21875"          # Hamming <= 25 instead of 27 in the vote test
  [ $n = combo ] && EXTRA="${COMBO_EXTRA:-}"
  if [ $n = r15 ]; then VTAG=base; RC=1.5; fi           # count radius 1.5 m: no new vote
  if [ $n != r15 ]; then
    CFG=$(cfg $n); INNER=""
    for s in $SEQS; do
      INNER+="scripts/tools/mem_run.sh 8 env DS_R3=1 $PY scripts/aerial/ds_run.py --desc-packed $CODES $EXTRA \
--desc-qfile $WORK_ROOT/demos/aerial/desc/dev/$s/qbin64_$DET.npz --seq $s --seq-det $DET --seq-cdet $DET -- \
--tag ds-r8-$n-$s --half 12500 --size 5000 --overlap 200 --B 512 --order stable --strips 0 --count-variant $VAR \
--piece-dirs --gpu-gb 8 --config $CFG --map $MAP --map-dir $DET --qvariant $VAR --no-terms > $L/r8-vote-$n-$s.log 2>&1 & "
    done
    $LOCK shared bash -c "${INNER}wait"
  fi
  for s in $SEQS; do
    P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
    { $P lists --seq $s --tag ds-r8-$VTAG-$s --run r8-$n-$s --det $DET --npieces 25 &&
      $P rescore --seq $s --run r8-$n-$s --code bin64 --det $DET --map $MAP --half 12500 --rcount $RC &&
      $P decide --seq $s --run r8-$n-$s --rule perq --dtag=-perq && $P table --run r8-$n-$s --level 1e-7
    } > "$L/r8-chain-$n-$s.log" 2>&1 &
  done
  wait
  echo "$n: $(tail -q -n 1 $L/r8-chain-$n-*.log | cut -c1-120 | tr '\n' ' ')"
done
