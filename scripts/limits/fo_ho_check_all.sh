#!/usr/bin/env bash
# The checks of the held-out run, one list run after the other as the GPU passes finish them
# (docs/lidar_fw_opposite.md section 13). hod1-ho is started separately.
#   bash scripts/limits/fo_ho_check_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
logs=data/work/demos/limits/fo/logs
# wait for the check of hod1-ho (3 parts) to end
until [ -f data/work/demos/limits/fo/check/c1-hod1-ho-n64-tail.part0of3.npz ] \
   && [ -f data/work/demos/limits/fo/check/c1-hod1-ho-n64-tail.part1of3.npz ] \
   && [ -f data/work/demos/limits/fo/check/c1-hod1-ho-n64-tail.part2of3.npz ]; do sleep 20; done
for name in hod1-sameall hod1-gse hod1-fn hod1-ho-ctl hod1-sameall-ctl; do
  until grep -q "scans ->" "$logs/ho-$name.log" 2>/dev/null; do
    if grep -q Traceback "$logs/ho-$name.log" 2>/dev/null; then echo "fault in $name" >&2; exit 1; fi
    sleep 20
  done
  bash scripts/limits/fo_ho_check1.sh "$name"
  echo "checked $name"
done
