#!/usr/bin/env bash
# The held-out run of the declared variant (docs/lidar_fw_opposite.md, section 13; approved 2026-11-26; one run).
# GPU passes, each under its own shared lock, then the check on the processor (4 processes of one thread each).
#   bash scripts/limits/fo_ho_run.sh gpu      # reference, lists, controls
#   bash scripts/limits/fo_ho_run.sh check    # the check of the best 64
#   env -u PYTHONPATH uv run python scripts/limits/fo_ho_eval.py
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
lock() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 "$@"; }
run() { env -u PYTHONPATH uv run python scripts/limits/fo_run.py "$@"; }
D1='{"engine.query_cap": 4096}'
case "$1" in
  gpu)
    # 1. the reference (its own localize; method values as stored)
    for s in ho sameall gse fn; do
      lock env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag horef --set "$s" --ref-only --no-objcount \
        > "$logs/ho-horef-$s.log" 2>&1
    done
    # 2. the lists of the variant (query cap 4,096, 512 bins, no candidate cap)
    for s in ho sameall gse fn; do
      lock env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag hod1 --tweak "$D1" --no-ref --no-objcount \
        --set "$s" > "$logs/ho-hod1-$s.log" 2>&1
    done
    # 3. the control: the variant's lists and the reference values (8 groups, object counts) on the reduced map
    for s in ho sameall; do
      lock env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag hod1 --tweak "$D1" --no-ref --no-objcount \
        --set "$s" --control > "$logs/ho-hod1-$s-ctl.log" 2>&1
      lock env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag horef8 --B 8 --set "$s" --control \
        > "$logs/ho-horef8-$s-ctl.log" 2>&1
    done
    ;;
  check)
    for k in 0 1 2 3; do
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run \
        python scripts/limits/fo_check.py --runs hod1-ho hod1-ho-ctl hod1-sameall hod1-sameall-ctl hod1-gse hod1-fn \
        --N 64 --order tail --tag c1 --part "$k/4" > "$logs/check-ho-$k.log" 2>&1 &
    done
    wait
    ;;
  *) echo "usage: fo_ho_run.sh gpu|check" >&2; exit 2 ;;
esac
