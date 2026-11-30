#!/usr/bin/env bash
# Round 10 (docs/sat_corner_cost.md): cheaper single-corner vote.
#   ds_r10.sh vote  --seq S --name r10-x [options of ds_r10_vote.py]   vote only (exclusive GPU lock: times are reported)
#   ds_r10.sh chain S r10-x                                           code count, per-query rule, two views, table
#   ds_r10.sh run   S r10-x [options]                                 vote + chain, logs desc/logs/<run>-<S>-*.log
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN=/home/leonard/git/ellipse-recog
export WORK_ROOT=${WORK_ROOT:-$MAIN/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 TRITON_DEFAULT_FP_FUSION=0 $MAIN/.venv/bin/python"
cmd=$1; shift
vote() { "$MAIN/scripts/tools/gpu_lock.sh" exclusive scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r10_vote.py "$@"; }
chain() {
  s=$1; run=$2-$1
  P="scripts/tools/mem_run.sh 10 $PY scripts/aerial/ds_r3.py"
  t0=$(date +%s.%N)
  $P rescore --seq "$s" --run "$run" --code bin64 --det harris05_d30k_ow4 --map big_d_harris05_d30k_ow4_z19 --half 12500 &&
    $P decide --seq "$s" --run "$run" --rule perq --dtag=-perq && $P table --run "$run" --level 1e-7
  echo "chain wall $(echo "$(date +%s.%N) - $t0" | bc) s"
}
case "$cmd" in
  vote) vote "$@" ;;
  chain) chain "$@" ;;
  run)
    s=$1; n=$2; shift 2
    vote --seq "$s" --name "$n" "$@" > "$L/$n-$s-vote.log" 2>&1
    tail -n 1 "$L/$n-$s-vote.log"
    chain "$s" "$n" > "$L/$n-$s-chain.log" 2>&1
    tail -n 2 "$L/$n-$s-chain.log" ;;
esac
