#!/usr/bin/env bash
# Adoption of repair A (docs/odo_fix.md section "Adoption (2026-12-25)"): variant A odometry for every Road Trip
# query drive of the accumulated run that does not have it yet. 8 processes with one GICP thread each (313 MB, about
# 170 ms per scan measured); routes in the order Glen Shields, loop 2025-07-18, loop 2025-08-06 (largest last).
# Each finished drive gets an empty marker <odometry file>.DONE; a failed drive is listed in adopt_failed.txt.
set -u
cd "$(dirname "$0")/../.."
OUT=/media/leonard/T9/ellipse-recog/odo_fix
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ODO_THREADS=1
one() {
  q="$1"; f="$OUT/A/rel_$q.npy"
  if [ -f "$f.DONE" ]; then return 0; fi
  if [ -f "$f" ]; then touch "$f.DONE"; return 0; fi
  if scripts/tools/mem_run.sh 1.5 env -u PYTHONPATH .venv/bin/python scripts/odo_fix/odo.py run "$q" --variants A \
       > "$OUT/adopt_logs/$q.log" 2>&1 && [ -f "$f" ]; then
    touch "$f.DONE"; echo "$(date +%T) done $q"
  else
    echo "$q" >> "$OUT/adopt_failed.txt"; echo "$(date +%T) FAILED $q"
  fi
}
export -f one; export OUT
mkdir -p "$OUT/adopt_logs"
GLEN="2024-12-03-10-24 2024-12-03-12-54 2024-12-03-13-34 2024-12-05-14-12 2024-12-05-14-25 2024-12-10-12-24 2024-12-23-16-27 2024-12-23-16-44 2024-12-23-17-01 2024-12-23-17-18 2025-01-08-10-59 2025-01-08-11-22 2025-01-08-12-28 2025-02-15-15-58 2025-02-15-16-08 2025-02-15-16-16 2025-02-15-16-25 2025-02-15-16-33 2025-02-15-16-58 2025-02-15-17-19 2025-02-21-14-51 2025-02-22-11-24 2025-02-22-11-32 2025-02-22-11-52 2025-02-22-12-01 2025-02-22-12-09 2025-02-22-12-18 2025-02-22-12-26 2025-09-22-13-16"
L0718="2025-07-18-10-33 2025-07-18-11-00 2025-07-18-11-25 2025-07-18-11-53"
L0806="2025-08-06-12-20 2025-08-06-08-35 2025-08-06-11-32 2025-08-06-10-48 2025-08-06-07-41 2025-08-06-07-05"
# drives that already had A (docs/odo_fix.md sections 4-5): marker only
OLDA="2024-12-03-13-13 2024-12-10-12-07 2024-12-10-12-38 2024-12-10-12-56 2024-12-04-11-56 2024-12-04-12-08 2024-12-04-12-19 2024-12-04-12-34 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24 2025-07-18-14-55 2025-07-18-15-12 2025-07-18-15-30 2025-07-18-15-48 2025-07-18-16-05 2025-08-13-09-01 2025-08-13-09-21 2025-08-13-09-46 2025-08-13-10-36 2025-08-13-07-54 2025-08-13-11-52"
for q in $OLDA; do one "$q"; done
echo $GLEN $L0718 $L0806 | tr ' ' '\n' | xargs -P 8 -I{} bash -c 'one {}'
echo "$(date +%T) CHAIN DONE"
