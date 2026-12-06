#!/usr/bin/env bash
# Task 1 (bit budget): probes of development scans, then the map table. One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
for s in kitti_dev nclt mulran; do
  [ -f "${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity/bits/probes_$s.npz" ] || \
    ./job.sh "probes_$s" gpu bits.py probes --set "$s" --n 60
done
./job.sh bits_maps cpu bits.py maps ${MAPS:+--maps $MAPS}
echo task1 done
