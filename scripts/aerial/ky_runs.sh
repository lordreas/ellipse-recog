#!/usr/bin/env bash
# Runs of the agent "key" (directions in the lookup key; docs/sat_key.md), TUNE part only. One step per call:
#   bash scripts/aerial/ky_runs.sh same100     # 100 km2 single map, single images, 2.5 m: no key (repeat) and 4 keys
#   ... same100L | ctl100 | eval100 | m2_625 | m2_2460 | m3_625     (GPUGB=2.5 for two piece chains at once)
# then scripts/aerial/ky_compare.py and scripts/aerial/pc_eval.py per tag.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/pieces_logs
mkdir -p "$L"
KY_OMP=${KY_OMP:-3}      # numpy threads of one job (the agent has 3 processor threads in all)
PY="env -u PYTHONPATH OMP_NUM_THREADS=$KY_OMP MKL_NUM_THREADS=$KY_OMP nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=3 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
GPUGB=${GPUGB:-5}   # allocator cap of one job (GB); the agent's total is 6 GB: two piece chains at GPUGB=2.5
run() {   # tag, args... (a run that stops for want of GPU memory is started again, at most 30 times, 2 min apart;
          # pc_run.py skips the pieces it has saved)
  local tag=$1; shift
  for try in $(seq 1 30); do
    if $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/pc_run.py --tag "$tag" --gpu-gb $GPUGB "$@" \
        > "$L/$tag.try.log" 2>&1; then cat "$L/$tag.try.log" >> "$L/$tag.log"; return 0; fi
    cat "$L/$tag.try.log" >> "$L/$tag.log"
    grep -q "out of memory\|OUT_OF_MEMORY\|ALLOC_FAILED" "$L/$tag.try.log" || break
    echo "$tag: GPU memory, try $try failed $(date +%T)"; sleep 120
  done
  echo "FAILED $tag"
}
case "$1" in
  same100)    # sameness at 100 km2 (reference h5000_single_dircd12k_h25_b512 = pc-tune-B5km-single-dircd12k-h25)
    run ky_h5000_single_dircd12k_h25_b512_ref --half 5000 --single --B 512 --order stable --strips 0 \
      --config configs/aerial/ft/c64_h25_f10n10.toml $DOPT
    for K in kb kd kf12 kf15; do
      run ky_h5000_single_dircd12k_h25_${K}_b512 --half 5000 --single --B 512 --order stable --strips 0 \
        --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  same100L)   # the same with the layout of stored descriptors and sub-cells (L), without and with the keys
    for K in L kbL kf15L; do
      run ky_h5000_single_dircd12k_h25_${K}_b512 --half 5000 --single --B 512 --order stable --strips 0 \
        --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  ctl100)     # the not-in-map control of the same (reference h5000_single_nim_dircd12k_h25_b512)
    for K in kb kf12 kf15; do
      run ky_h5000_single_nim_dircd12k_h25_${K}_b512 --half 5000 --single --exclude-flight --B 512 --order stable \
        --strips 0 --config configs/aerial/ky/c64_h25_f10n10_${K}.toml $DOPT
    done ;;
  eval100)    # per-query CSVs, decision with the control, list coverage (count order and tail order)
    for K in kb kf12 kf15; do
      T=ky_h5000_single_dircd12k_h25_${K}_b512; R=ky-tune-B5km-single-dircd12k-h25-${K}
      $M scripts/aerial/pc_eval.py --tag $T --run $R
      $M scripts/aerial/pc_eval.py --tag ky_h5000_single_nim_dircd12k_h25_${K}_b512 --run ky-tune-B5km-single-nim-dircd12k-h25-${K}
      $M scripts/aerial/pc_decide.py --tag $T --control-tag ky_h5000_single_nim_dircd12k_h25_${K}_b512
      $M scripts/aerial/pc_lists.py $R-g512-s0
      $M scripts/aerial/pc_order.py --tags $T --B 512
    done ;;
  m2_625)     # 625 km2, layout + bound key: single images 2.5 m (ref h12500_p5_dircd12k_h25_b512), strips cap 4,096 2 m
    run ky_h12500_p5_dircd12k_h25_kbL_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL.toml $DOPT --piece-dirs
    run ky_h12500_p5_dircd12kq4k_kbL_b512 --half 12500 --size 5000 --B 512 --order stable --strips 3 \
      --config configs/aerial/ky/c64_q4k_f10n10_kbL.toml $DOPT --piece-dirs ;;
  m2_2460)    # 2,460 km2 (100 pieces, 200 m overlap), the same (ref single images h24800_p5o200_dircd12k_h25_b512)
    run ky_h24800_p5o200_dircd12k_h25_kbL_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable \
      --strips 0 --config configs/aerial/ky/c64_h25_f10n10_kbL.toml $DOPT --piece-dirs
    # strips: the first 51 tune queries (costs; no tune reference of these strips at 2,460 km2)
    run ky_h24800_p5o200_dircd12kq4k_kbL_b512_l51 --half 24800 --size 5000 --overlap 200 --B 512 --order stable \
      --strips 3 --config configs/aerial/ky/c64_q4k_f10n10_kbL.toml $DOPT --piece-dirs --limit 51 ;;
  m3_625)     # M3 at 625 km2: the budget spent on recall (single images, layout + bound key; base = m2_625 single),
              # in order of promise (a single image forms about 1,200 triples with 8 neighbours: 4,096 = 2,048 there)
    for V in kbL_t12q4k kbL_q2k f15; do
      C=configs/aerial/ky/c64_h25_f10n10_${V}.toml
      [ $V = f15 ] && C=configs/aerial/ky/c64_h25_f15n10_kbL.toml
      run ky_h12500_p5_dircd12k_h25_${V}_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
        --config $C $DOPT --piece-dirs
    done ;;
  m3d_625)    # the rest of M3 at 625 km2 (a second chain)
    run ky_h12500_p5_dircd12k_h25_kbL_t10q2k_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL_t10q2k.toml $DOPT --piece-dirs
    run ky_h12500_p5_dircd12k_h25_kbL_nostop_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL.toml $DOPT --piece-dirs --map-select ''
    run ky_h12500_p5_dircd12k_h30_kbL_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h30_f10n10_kbL.toml $DOPT --piece-dirs ;;
  m3b_625)    # closed without the key, repeated because the cheaper lookup removes its cost reason: no stop list
    run ky_h12500_p5_dircd12k_h25_kbL_nostop_b512 --half 12500 --size 5000 --B 512 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL.toml $DOPT --piece-dirs --map-select '' ;;
  m3_2460)    # M3 at 2,460 km2: the best variant of 625 km2 so far (10 query neighbours, 2,048 query triples)
    V=${V:-kbL_t10q2k}
    run ky_h24800_p5o200_dircd12k_h25_${V}_b512 --half 24800 --size 5000 --overlap 200 --B 512 --order stable \
      --strips 0 --config configs/aerial/ky/c64_h25_f10n10_${V}.toml $DOPT --piece-dirs ${PIECES:+--pieces $PIECES} ;;
  t12_100)    # lead's request: take 12 on both sides, no query cap, (a) 1.7 m / 10 deg, (b) 2.1 m / 7.5 deg; 100 km2 as
              # one piece (the map triples with take 12 are built by the piece builder), and the not-in-map control
    for K in t12nc_h17_f10n10 t12nc_h21_f75n10; do
      run ky_h5000_p10_dircd12k_${K}_kbL_b512 --half 5000 --size 10001 --B 512 --order stable --strips 0 \
        --config configs/aerial/ky/c64_${K}_kbL.toml $DOPT
      run ky_h5000_single_nim_dircd12k_${K}_kbL_b512 --half 5000 --single --exclude-flight --B 512 --order stable \
        --strips 0 --config configs/aerial/ky/c64_${K}_kbL.toml $DOPT
    done ;;
  t12_100c)   # lead's correction: the take-12 setting once at 2.0 m / 10 deg, 2,048 bins (512 as a prefix), and its control
    run ky_h5000_p10_dircd12k_t12nc_h20_f10n10_kbL_b2048 --half 5000 --size 10001 --B 2048 --order stable --strips 0 \
      --config configs/aerial/ky/c64_t12nc_h20_f10n10_kbL.toml $DOPT
    run ky_h5000_single_nim_dircd12k_t12nc_h20_f10n10_kbL_b2048 --half 5000 --single --exclude-flight --B 2048 \
      --order stable --strips 0 --config configs/aerial/ky/c64_t12nc_h20_f10n10_kbL.toml $DOPT ;;
  ref100b2048)  # the reference setting (take 8, cap 1,024, 2.5 m) with 2,048 bins: the comparison of the take-12 run
    run ky_h5000_single_dircd12k_h25_kbL_b2048 --half 5000 --single --B 2048 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL.toml $DOPT ;;
  t12q4k_b2048_625)  # lead's point 2: 12 query neighbours, 4,096 query triples, 2,048 verified bins per piece, 625 km2
    run ky_h12500_p5_dircd12k_h25_kbL_t12q4k_b2048 --half 12500 --size 5000 --B 2048 --order stable --strips 0 \
      --config configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml $DOPT --piece-dirs ${PIECES:+--pieces $PIECES} ;;
  m2s_2460)   # the strips of M2 at 2,460 km2 alone (51 queries)
    run ky_h24800_p5o200_dircd12kq4k_kbL_b512_l51 --half 24800 --size 5000 --overlap 200 --B 512 --order stable \
      --strips 3 --config configs/aerial/ky/c64_q4k_f10n10_kbL.toml $DOPT --piece-dirs --limit 51 ;;
  t12q4k_b2048_2460)  # lead's point 2 at 2,460 km2: the same with 2,048 verified bins per piece
    run ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b2048 --half 24800 --size 5000 --overlap 200 --B 2048 --order stable \
      --strips 0 --config configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml $DOPT --piece-dirs ${PIECES:+--pieces $PIECES} ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
