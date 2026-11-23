#!/usr/bin/env bash
# Night 2026-11-23, agent features: the oracle funnel for the baseline and the E runs (100 km2, single images).
#   bash scripts/aerial/ft_funnel_e.sh base|E1|E3h25|E3h30|E2mt12|E2mt16
set -uo pipefail
cd "$(dirname "$0")/../.."
FN="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/aerial/ft_funnel.py --half 5000"
LOG=/home/leonard/git/ellipse-recog/data/work/demos/aerial
for E in "$@"; do
  case $E in
    base) $FN --run ft-tune-B5km-c64_f10n10_cd12k-s0 > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
    E1) $FN --run ft-tune-B5km-c64_f10n10_cd12k_nosel-s0 --no-stop > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
    E3h25) $FN --run ft-tune-B5km-c64_h25_f10n10_cd12k-s0 --config configs/aerial/ft/c64_h25_f10n10.toml > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
    E3h30) $FN --run ft-tune-B5km-c64_h30_f10n10_cd12k-s0 --config configs/aerial/ft/c64_h30_f10n10.toml > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
    E2mt12) $FN --run ft-tune-B5km-c64_f10n10_cd12k_mt12-s0 --map-take 12 > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
    E2mt16) $FN --run ft-tune-B5km-c64_f10n10_cd12k_mt16-s0 --map-take 16 > $LOG/ft_funnel_b5_$E.log 2>&1 ;;
  esac
  echo "== $E"; tail -n 3 $LOG/ft_funnel_b5_$E.log
done
