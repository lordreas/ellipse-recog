#!/usr/bin/env bash
# Review experiment E7 (docs/proof/no_type.md): two streams (NCLT, MulRan), at most two processes. Per stream: map
# build check (default) and map build with one type label, map-only step on both, queries on both; then the tables.
# Log: <OUT>/chain.log, end marker "END no_type_chain".
set -u
cd "$(dirname "$0")/../.."
OUT=/media/leonard/T9/ellipse-recog/no_type
mkdir -p "$OUT"
LOG=$OUT/chain.log
cpu() { scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/no_type.py "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/no_type.py "$@"; }
stream() {
  local s=$1 own=$2 ctl=$3
  for v in default one; do for k in $own $ctl; do cpu build --key $k --variant $v; done; done
  for v in default one; do for k in $own $ctl; do gpu mapstep --key $k --variant $v; done; done
  for v in default one; do for kind in own ctl; do gpu run --set $s --kind $kind --variant $v; done; done
  echo "stream $s end $(date '+%F %T')"
}
{
  echo "START $(date '+%F %T')"
  stream nclt lm_test2 control_kitti00_lm_test2 > "$OUT/chain_nclt.log" 2>&1 &
  stream mulran ours_u_Riverside01 ours_u_DCC01 > "$OUT/chain_mulran.log" 2>&1 &
  wait
  tail -n 2 "$OUT/chain_nclt.log" "$OUT/chain_mulran.log"
  env -u PYTHONPATH uv run python scripts/proof/no_type.py table > "$OUT/table.txt" 2>&1
  echo "table exit $?"
  echo "END no_type_chain $(date '+%F %T')"
} >> "$LOG" 2>&1
