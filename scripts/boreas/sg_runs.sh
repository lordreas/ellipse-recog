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
  map-dense)   # tried on Glen Shields: map from every point, 1 point per voxel. Killed at the 10 GB limit in the
               # clustering of its tiles (also with 3 workers); not pursued (docs/lidar_baseline_seg.md section 3)
    env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split "${SG_SPLIT:-outbound}" --workers "$W" \
        --params '{"point_step": 1, "voxel_min_points": 1}' ;;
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
  oracle)       # ORACLE diagnosis: the freeway map cut to 2.5 km around the true position (about the size of the
                # Glen Shields map); the truth enters the method's input, so these rows are never results
    for v in "" "-dense"; do
      p='{}'; [ -n "$v" ] && p="$DENSE"
      run --map-split freeway --sets FA --uids "$SUB/uids_FA_e10.txt" --form submap --params "$p" \
          --oracle-window 2500 --run-id "sg-fw-sub$v-FA-win2500"
      run --map-split freeway --sets FB FC --uids "$SEG/uids_FBFC_e10.txt" --form submap --params "$p" \
          --oracle-window 2500 --run-id "sg-fw-sub$v-NB-win2500"
    done ;;
  rank)         # ORACLE: feature-space rank of the true map segment, Glen Shields and freeway
    env -u PYTHONPATH uv run python scripts/boreas/sg_rank.py --run sg-gs-val-sub --map-split outbound --tag gs-sub \
        --workers "$W"
    env -u PYTHONPATH uv run python scripts/boreas/sg_rank.py --run sg-fw-sub-FA --map-split freeway --tag fw-sub-FA \
        --workers "$W"
    env -u PYTHONPATH uv run python scripts/boreas/sg_rank.py --run sg-gs-val-sub-dense --map-split outbound \
        --tag gs-sub-dense --workers "$W"
    env -u PYTHONPATH uv run python scripts/boreas/sg_rank.py --run sg-fw-sub-dense-FA --map-split freeway \
        --tag fw-sub-dense-FA --workers "$W" ;;
  tables)       # per-scan tables (data/work/demos/limits/tables/sg-*.csv) and summaries (seg/sg-*.md)
    py() { env -u PYTHONPATH uv run python "$@"; }
    py scripts/boreas/sg_val.py sg-gs-val-sub sg-gs-val-scan sg-gs-val-scan-dense sg-gs-val-sub-dense
    py scripts/boreas/sg_table.py --name scan --runs sg-fw-scan-FA sg-fw-scan-NB --guard sg-fw-scan-E --ref scan \
        --gc 3 4 5 6
    py scripts/boreas/sg_table.py --name scan-dense --runs sg-fw-scan-dense-FA sg-fw-scan-dense-NB \
        --guard sg-fw-scan-dense-E --ref scan --gc 3 4 5 6
    py scripts/boreas/sg_table.py --name submap --runs sg-fw-sub-FA sg-fw-sub-NB --guard sg-fw-sub-E --ref submap \
        --gc 3 4 5 6
    py scripts/boreas/sg_table.py --name submap-dense --runs sg-fw-sub-dense-FA sg-fw-sub-dense-NB \
        --guard sg-fw-sub-dense-E --ref submap --gc 3 4 5 6
    py scripts/boreas/sg_table.py --name submap-win2500 --runs sg-fw-sub-FA-win2500 sg-fw-sub-NB-win2500 \
        --ref submap --gc 3 4 5 6
    py scripts/boreas/sg_table.py --name submap-dense-win2500 --runs sg-fw-sub-dense-FA-win2500 \
        sg-fw-sub-dense-NB-win2500 --ref submap --gc 3 4 5 6 ;;
  *)
    echo "unknown step $step"; exit 2 ;;
esac
