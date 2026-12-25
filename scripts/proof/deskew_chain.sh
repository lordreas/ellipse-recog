#!/usr/bin/env bash
# M31 de-skew check (docs/proof/deskew_check.md): all parts of the three query variants on both freeway drives, one
# job at a time (each part under the shared GPU lock and a memory limit), then the tables.
set -u
cd "$(dirname "$0")/../.."
OUT=${DESKEW_OUT:-/media/leonard/T9/ellipse-recog/deskew_check}
mkdir -p "$OUT/logs"
PARTS=6
for v in i ii iii; do
  for d in 2025-08-13-11-52 2025-08-13-07-54; do
    for p in $(seq 0 $((PARTS - 1))); do
      scripts/tools/mem_run.sh 12 scripts/tools/gpu_lock.sh shared \
        env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python scripts/proof/deskew_check.py run "$d" "$v" \
        --part "$p" --parts "$PARTS" >> "$OUT/logs/chain.log" 2>&1 || echo "FAIL $v $d $p" >> "$OUT/logs/chain.log"
    done
  done
done
env -u PYTHONPATH uv run python scripts/proof/deskew_check.py table >> "$OUT/logs/chain.log" 2>&1
echo CHAIN_DONE >> "$OUT/logs/chain.log"
