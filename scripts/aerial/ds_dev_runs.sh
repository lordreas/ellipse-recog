#!/usr/bin/env bash
# The frozen descriptor variant on development flights (agent "desc", docs/sat_desc.md section 8).
#   bash scripts/aerial/ds_dev_runs.sh check                 # identity of the chain on the AMtown01 tune dense run
#   bash scripts/aerial/ds_dev_runs.sh codes <seq>           # query codes (processor or GPU: DS_DEVICE)
#   bash scripts/aerial/ds_dev_runs.sh vote <seq> <pieces> <job>   # the dense vote with the code test on some pieces
#                                                                    (shared GPU lock held by the caller)
#   bash scripts/aerial/ds_dev_runs.sh chain <seq> [<tag> <run>]     # lists, descriptor count, decision, table
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/desc/logs
mkdir -p "$L"
PY="env -u PYTHONPATH OMP_NUM_THREADS=${THREADS:-2} .venv/bin/python"
M="scripts/tools/mem_run.sh ${MEM:-10}"
THR8=0.20449131887372435                           # h12k, 1/8 of the chance pairs (desc/thr_sp50_m32.json)
case "$1" in
  check)
    for s in lists rescore decide table; do
      $M $PY scripts/aerial/ds_dev.py $s --seq AMtown01-tune --tag ds-d12f8 --run chk-tune-d12f8 || exit 1
    done ;;
  codes)
    $M $PY scripts/aerial/ds_dev.py codes --seq "$2" > "$L/dev-codes-$2.log" 2>&1 ;;
  vote)
    seq=$2; pcs=$3; job=$4
    $M $PY scripts/aerial/ds_run.py --desc-thr $THR8 --desc-set h12kbox --seq "$seq" \
      --desc-qfile "$WORK_ROOT/demos/aerial/desc/dev/$seq/query_R12_harris05_d12k_ow4.npz" -- \
      --tag "ds-dev-$seq-d12f8" --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 \
      --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --gpu-gb 3 --config configs/aerial/standard/single.toml \
      --map big_d_harris05_d12k_ow4_z19 --map-dir harris05_d12k_ow4 --qvariant d_harris05_d12k_ow4_z19 \
      --pieces "$pcs" > "$L/dev-vote-$seq-$job.log" 2>&1 ;;
  chain)
    seq=$2; tag=${3:-ds-dev-$seq-d12f8}; run=${4:-$seq-d12f8}
    for s in lists rescore decide table; do
      $M $PY scripts/aerial/ds_dev.py $s --seq "$seq" --tag "$tag" --run "$run" || exit 1
    done ;;
esac
