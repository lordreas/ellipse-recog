#!/usr/bin/env bash
# Runs of the piece method (brief "pieces", docs/sat_pieces.md), TUNE part only. One step per call:
#   bash scripts/aerial/pc_runs.sh single5      # 100 km2 as one piece: engine order B=8 (identity), stable B=512
#   bash scripts/aerial/pc_runs.sh pieces5      # 100 km2 in 4 pieces of 5 km: built, and split from the single map
#   bash scripts/aerial/pc_runs.sh pieces12     # 625 km2 in 25 pieces without direction: B=128, tolerance 1.5 m
#   bash scripts/aerial/pc_runs.sh build24      # 2,460 km2: build the 100 pieces (CPU)
#   bash scripts/aerial/pc_runs.sh pieces24     # 2,460 km2: B=512, tolerance 2 m and 1.5 m
#   bash scripts/aerial/pc_runs.sh dir5|dir12|dir24   # the same with the direction filter and count (10 deg)
#   bash scripts/aerial/pc_runs.sh decide5|overlap5|nodir24  # decision controls, overlap check, 2,460 km2 without direction
# then scripts/aerial/pc_eval.py per tag (see docs/sat_pieces.md).
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
mkdir -p "$L"
PY="env -u PYTHONPATH OMP_NUM_THREADS=8 nice -n 10 uv run python"
CFG=configs/aerial/p3_final/tri_harris5k_cap64m.toml
CFG15=configs/aerial/p3_final/tri_harris5k_cap64m_h15.toml
DIR=configs/aerial/ft/c64_f10n10.toml                    # direction filter and count, 10 deg (features work)
DIR15=configs/aerial/ft/c64_h15_f10n10.toml
DIRN5=configs/aerial/pc/c64_f10n5.toml                   # direction count 5 deg (decision study)
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19"
run() {   # tag, args...
  local tag=$1; shift
  $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" "$@" > "$L/$tag.log" 2>&1 \
    || echo "FAILED $tag"
}
case "$1" in
  single5)
    run h5000_single_topk8 --half 5000 --single --B 8 --order topk --strips 0 3 --config $CFG
    run h5000_single_b512 --half 5000 --single --B 512 --order stable --strips 0 3 --config $CFG ;;
  pieces5)
    run h5000_p5_b512 --half 5000 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG
    run h5000_p5split_b512 --half 5000 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG --split-single ;;
  dir5)
    run h5000_single_dir_topk8 --half 5000 --single --B 8 --order topk --strips 0 3 --config $DIR $DOPT
    run h5000_single_dir_b512 --half 5000 --single --B 512 --order stable --strips 0 3 --config $DIR $DOPT
    run h5000_p5_dir_b512 --half 5000 --size 5000 --B 512 --order stable --strips 0 3 --config $DIR $DOPT ;;
  decide5)    # single 100 km2 map, direction count 10 and 5 deg, with the not-in-map control (flight area removed)
    run h5000_single_dir_b512_nim --half 5000 --single --exclude-flight --B 512 --order stable --strips 0 3 --config $DIR $DOPT
    run h5000_single_dirn5_b512 --half 5000 --single --B 512 --order stable --strips 0 3 --config $DIRN5 $DOPT
    run h5000_single_dirn5_b512_nim --half 5000 --single --exclude-flight --B 512 --order stable --strips 0 3 --config $DIRN5 $DOPT ;;
  overlap5)   # 100 km2 in 4 pieces with an overlap of 200 m (every place inside one piece), direction
    run h5000_p5o200_dir_b512 --half 5000 --size 5000 --overlap 200 --B 512 --order stable --strips 0 3 --config $DIR $DOPT ;;
  dir12)
    run h12500_p5_dir_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $DIR $DOPT
    run h12500_p5_dir_b512_h15 --half 12500 --size 5000 --B 512 --order stable --strips 0 3 --config $DIR15 $DOPT ;;
  dir24)      # 2,460 km2, overlapping pieces (200 m), direction filter and count 10 deg (needs the +-24.8 km directions)
    run h24800_p5o200_dir_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 0 3 --config $DIR $DOPT --piece-dirs ;;
  nodir24)    # 2,460 km2, overlapping pieces, no direction, tolerance 1.5 m, 128 bins per piece
    run h24800_p5o200_b128_h15 --half 24800 --size 5000 --overlap 200 --B 128 --order stable --strips 0 3 --config $CFG15 ;;
  pieces12)   # 625 km2 without direction, tolerance 1.5 m, 128 bins per piece
    run h12500_p5_b128_h15 --half 12500 --size 5000 --B 128 --order stable --strips 0 3 --config $CFG15 ;;
  build24)
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 nice -n 10 uv run python scripts/aerial/pc_run.py \
      --tag build24 --half 24800 --size 5000 --build-only --config $CFG > "$L/build24.log" 2>&1 || echo "FAILED build24" ;;
  pieces24)
    run h24800_p5_b512 --half 24800 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG
    run h24800_p5_b512_h15 --half 24800 --size 5000 --B 512 --order stable --strips 0 3 --config $CFG15 ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
