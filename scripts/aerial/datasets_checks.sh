#!/usr/bin/env bash
# Truth checks of the prepared MARS-LVIG runs (docs/aerial_datasets.md section 3.3). Run from the repository root.
#   bash scripts/aerial/datasets_checks.sh [oracle|cross|stats|vpairmap|all]
set -uo pipefail
M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
what=${1:-all}
if [ "$what" = oracle ] || [ "$what" = all ]; then
  $M scripts/aerial/uavscenes_check.py | tail -12
  $M scripts/aerial/uavscenes_vs_bag.py
  for s in AMtown01 AMtown02 AMtown03 AMvalley01 AMvalley02 AMvalley03; do
    $M scripts/aerial/oracle_overlay.py $s --n 40 --figs 3 | tail -1
  done
fi
if [ "$what" = cross ] || [ "$what" = all ]; then
  for p in "AMtown02 AMtown01" "AMtown03 AMtown01" "AMvalley02 AMvalley01" "AMvalley03 AMvalley01" \
           "HKairport02 HKairport01" "HKairport03 HKairport01" "HKairport_GNSS01 HKairport01" \
           "HKairport_GNSS02 HKairport01" "HKairport_GNSS03 HKairport01" "HKairport_GNSS_Evening HKairport01" \
           "HKisland02 HKisland01" "HKisland03 HKisland01" "HKisland_GNSS01 HKisland01" \
           "HKisland_GNSS02 HKisland01" "HKisland_GNSS03 HKisland01" "HKisland_GNSS_Evening HKisland01"; do
    $M scripts/aerial/cross_run.py $p --n 40 | tail -1
  done
fi
if [ "$what" = stats ] || [ "$what" = all ]; then
  $M scripts/aerial/seq_stats.py AMtown01 AMtown02 AMtown03 AMvalley01 AMvalley02 AMvalley03
  for s in AMtown02 AMvalley01 HKairport01 HKairport_GNSS_Evening HKisland01 HKisland_GNSS_Evening; do
    $M scripts/aerial/contact_sheet.py $s --n 12
  done
  $M scripts/aerial/tile_boxes.py
fi
if [ "$what" = vpairmap ] || [ "$what" = all ]; then
  # VPAIR map (docs/aerial_datasets.md section 10): even segments only (the odd ones are locked)
  $M scripts/aerial/vpair_map_check.py --figs 6 | tail -3
fi
