#!/usr/bin/env bash
# Joined-scan baselines on the two drives of loop 2025-08-06 whose A odometry came last (2025-08-06-11-32, -12-20;
# lab NAS only), then the evaluation (docs/boreas_rt_baselines_same.md). Two workers (BEVPlace++ + Scan Context;
# EgoNN) on the same chunks in the same order, so that the second reads the scans from the page cache.
# The BEVPlace++ and EgoNN map files of the cache were removed on 2026-12-25 15:02 (markers left): the l0806 maps are
# built again first (map drive on the T9; Scan Context map kept), then chunk 0 of the stored drive 2025-08-06-10-48 is
# run again into a check file and compared with the stored rows.
# After it: doc_tables.py, then counts.py, then the text of the document.
set -uo pipefail
M=/home/leonard/git/ellipse-recog
here="$M/scripts/boreas/rt_baselines_same"
O="$M/data/work/demos/boreas_rt_baselines_same"
C=/media/leonard/T9/ellipse-recog/rt_baselines_same
L="$O/chain_l0806.log"
CHK=rt_l0806_map__2025-08-06-10-48#0.jsonl
echo "$(date '+%F %T') start" >> "$L"
for m in bevplace egonn; do                                  # stale markers of the removed maps: rebuild
  [ -f "$C/maps/$m/l0806/.built" ] && [ ! -e "$C/maps/$m/l0806/$m.npz" ] && mv "$C/maps/$m/l0806/.built" "$C/maps/$m/l0806/.built_removed_20261225"
done
check() {   # worker: chunk 0 of 2025-08-06-10-48 against the rebuilt map, kept as check file, stored merged rows untouched
  local w=$1 d=runs; [ "$w" = egonn ] && d=runs_egonn
  if [ "$w" = main ]; then
    RTB_METHODS="bevplace sc" OMP_NUM_THREADS=1 "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 4 \
      env -u PYTHONPATH "$M/.venv/bin/python" rtbs.py query l0806 rt_l0806_map 2025-08-06-10-48#0 < /dev/null >> "$L.out" 2>&1
  else
    RTB_METHODS=egonn OMP_NUM_THREADS=1 "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 3 \
      env -u PYTHONPATH PYTHONPATH="$M/src" EGONN_DEVICE=cuda EGONN_THREADS=1 \
      "$M/data/work/demos/spires_baselines/env/me_gpu/bin/python" rtbs.py query l0806 rt_l0806_map 2025-08-06-10-48#0 \
      < /dev/null >> "$L.out" 2>&1
  fi
  [ -f "$C/$d/$CHK" ] && mv "$C/$d/$CHK" "$C/$d/check_$CHK"
  echo "$(date '+%F %T') check $w done" >> "$L"
}
worker() {
  cd "$here"
  TAG=_l0806 "$here/chain.sh" "$1" map:l0806
  check "$1"
  TAG=_l0806 "$here/chain.sh" "$1" qnas:l0806
}
worker main &
worker egonn &
wait
cd "$here"
ev() { "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH OMP_NUM_THREADS=2 "$M/.venv/bin/python" rtbs_eval.py "$@" \
         >> "$L.out" 2>&1; echo "$(date '+%F %T') exit $?: eval $*" >> "$L"; }
env -u PYTHONPATH "$M/.venv/bin/python" rtbs.py mergerows >> "$L.out" 2>&1
ev all; ev all ufa_a; ev all ufa3; ev single
echo "$(date '+%F %T') CHAIN_L0806_DONE" >> "$L"
