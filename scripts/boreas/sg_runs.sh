#!/usr/bin/env bash
# Runs of the SegMatch baseline (docs/lidar_baseline_seg.md). Usage: scripts/boreas/sg_runs.sh <step> [workers]
# Steps: maps | forest | val | smoke | fw-scan | fw-sub | guards | tables. Every step resumes (sg_run.py skips the
# uids already in rows.jsonl). Processor only; each worker is one thread.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"
main="$(cd "$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"   # data/ of the main checkout
export BOREAS_ROOT="${BOREAS_ROOT:-$main/data/boreas}"
export WORK_ROOT="${WORK_ROOT:-$main/data/work}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
step="$1"
W="${2:-6}"
SEG="$WORK_ROOT/demos/boreas/baselines/seg"
FOREST="$SEG/forest/gs-val/forest.xml"
THR="${SG_THR:-0.0}"          # forest threshold: largest false positive rate <= 0.2 on the held-out pairs (forest.json)
SUB="$WORK_ROOT/demos/scale/submap/freeway"
DENSE='{"point_step": 1, "voxel_min_points": 1}'   # query input filter chosen on Glen Shields validation
mkdir -p "$SEG/logs"
run() { env -u PYTHONPATH uv run python scripts/boreas/sg_run.py --forest "$FOREST" --rf-threshold "$THR" \
          --workers "$W" "$@"; }
case "$step" in
  maps)
    env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split outbound --workers "$W"
    env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split freeway --workers "$W" ;;
  map-dense)   # tuning check on Glen Shields: map from every point, 1 point per voxel (few workers: memory)
    env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split "${SG_SPLIT:-outbound}" --workers "$W" \
        --params '{"point_step": 1, "voxel_min_points": 1}' ;;
  val-dense-map)
    run --map-split outbound --sets A B B2 C D E --split validation --form submap \
        --map-params '{"point_step": 1, "voxel_min_points": 1}' --run-id sg-gs-val-sub-densemap
    run --map-split outbound --sets A B B2 C D E --split validation --form scan \
        --map-params '{"point_step": 1, "voxel_min_points": 1}' --run-id sg-gs-val-scan-densemap ;;
  forest)
    env -u PYTHONPATH uv run python scripts/boreas/sg_train.py --tag gs-val --workers "$W" ;;
  val)
    run --map-split outbound --sets A B B2 C D E --split validation --form submap --run-id sg-gs-val-sub
    run --map-split outbound --sets A B B2 C D E --split validation --form scan --run-id sg-gs-val-scan
    run --map-split outbound --sets A B B2 C D E --split validation --form scan \
        --params '{"point_step": 1, "voxel_min_points": 1}' --run-id sg-gs-val-scan-dense
    run --map-split outbound --sets A B B2 C D E --split validation --form submap \
        --params '{"point_step": 1, "voxel_min_points": 1}' --run-id sg-gs-val-sub-dense ;;
  smoke)        # 200 scans of the same-direction drive, evenly spaced
    run --map-split freeway --sets FA --limit 200 --form scan --run-id sg-fw-smoke-scan
    run --map-split freeway --sets FA --uids "$SUB/uids_FA_e10.txt" --limit 200 --form submap \
        --run-id sg-fw-smoke-sub
    run --map-split freeway --sets FA --uids "$SUB/uids_FA_e10.txt" --limit 200 --form submap --params "$DENSE" \
        --run-id sg-fw-smoke-sub-dense ;;
  fw-sub)       # the subsample of the reference's submap runs (every 10th query of FA, FB, FC)
    cat "$SUB/uids_FB_e10.txt" "$SUB/uids_FC_e10.txt" > "$SEG/uids_FBFC_e10.txt"
    for v in "" "-dense"; do
      p='{}'; [ -n "$v" ] && p="$DENSE"
      run --map-split freeway --sets FA --uids "$SUB/uids_FA_e10.txt" --form submap --params "$p" \
          --run-id "sg-fw-sub$v-FA"
      run --map-split freeway --sets FB FC --uids "$SEG/uids_FBFC_e10.txt" --form submap --params "$p" \
          --run-id "sg-fw-sub$v-NB"
    done ;;
  fw-scan)      # every scan of both query drives
    for v in "" "-dense"; do
      p='{}'; [ -n "$v" ] && p="$DENSE"
      run --map-split freeway --sets FA --form scan --params "$p" --run-id "sg-fw-scan$v-FA"
      run --map-split freeway --sets FB FC FE --form scan --params "$p" --run-id "sg-fw-scan$v-NB"
    done ;;
  guards)       # Glen Shields set E (test, 615 scans, 7-18 km from the freeway) against the freeway map
    for v in "" "-dense"; do
      p='{}'; [ -n "$v" ] && p="$DENSE"
      run --map-split freeway --from-split outbound --sets E --split test --form scan --params "$p" \
          --run-id "sg-fw-scan$v-E"
      run --map-split freeway --from-split outbound --sets E --split test --form submap --params "$p" \
          --run-id "sg-fw-sub$v-E"
    done ;;
  *)
    echo "unknown step $step"; exit 2 ;;
esac
