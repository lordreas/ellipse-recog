#!/usr/bin/env bash
# Build every product of one map area (docs/aerial_maps.md): corner chunks, box landmarks, pieces of 5 km with 200 m
# overlap and their triples (5,000 and 12,000 corners per km2), the dense count set, the 32-byte codes per corner.
# The map area is a definition of src/ellipse_recog/aerial/mapdef.py (tiles, local frame, box, calibration shift).
#
#   bash scripts/aerial/maps_build.sh <area> [half_m] [step ...]
#   area: vpair | hkairport | hkisland | ...; half_m: half width of a square box around the map centre
#   ("-" or none: the fixed box of the area); steps (default all, in this order):
#     frontend  corner chunks, $J processes (default 6); resumable; waits for nothing (chunks whose tiles are not on
#               disk yet are left; run again later, or WATCH=5 to repeat every 5 minutes until the box is done)
#     left      exit 1 if a chunk of the box is not done
#     pieces    box landmarks and pieces (5,000 per km2, then 12,000 per km2), one process each
#     countset  the dense count set of the box (one file)
#     codes     32-byte codes of both corner sets (processor, $CW workers x 3 threads; default 2), then the codes in
#               the order of the dense box landmarks
#     stats     corner density (JSON and density maps)
# Every step is resumable and skips what is done. Products: data/work/demos/aerial/maps/<area>/.
set -euo pipefail
cd "$(dirname "$0")/../.."
AREA=${1:?area}; HALF=${2:--}; shift $(( $# >= 2 ? 2 : 1 ))
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(frontend left pieces countset codes stats)
J=${J:-6}; CW=${CW:-2}; WATCH=${WATCH:-0}
WORK=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK/demos/aerial/maps/$AREA/logs; mkdir -p "$L"
PY="env -u PYTHONPATH uv run python"
M="scripts/tools/mem_run.sh"
if [ "$HALF" = "-" ]; then HKM=(); HM=(); TAG=box; else HKM=(--half-km "$(python3 -c "print($HALF/1000)")"); HM=(--half "$HALF"); TAG=h${HALF%.*}; fi
DETS="harris05_d5k harris05_d5k_ow4 harris05_d12k_ow4"
for s in "${STEPS[@]}"; do
  echo "$(date '+%F %T') $AREA $TAG: $s"
  case "$s" in
    frontend)
      W=(); [ "$WATCH" != 0 ] && W=(--watch "$WATCH")
      for k in $(seq 0 $((J - 1))); do
        $M 3 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/aerial/bigmap_frontend.py --area "$AREA" "${HKM[@]}" \
          --detectors $DETS --shard "$k/$J" "${W[@]}" > "$L/frontend_${TAG}_$k.log" 2>&1 &
      done
      wait ;;
    left)
      $PY scripts/aerial/bigmap_frontend.py --area "$AREA" "${HKM[@]}" --detectors $DETS --left ;;
    pieces)
      for mp in big_d_harris05_d5k_z19 big_d_harris05_d12k_ow4_z19; do
        $M 10 $PY scripts/aerial/pc_run.py --tag "build-$AREA" --area "$AREA" "${HM[@]}" --map "$mp" --size 5000 \
          --overlap 200 --config configs/aerial/standard/single.toml --build-only > "$L/pieces_${TAG}_$mp.log" 2>&1
        tail -1 "$L/pieces_${TAG}_$mp.log"
      done ;;
    countset)
      $M 8 $PY scripts/aerial/g2_mapcache.py --area "$AREA" "${HM[@]}" > "$L/countset_$TAG.log" 2>&1
      tail -1 "$L/countset_$TAG.log" ;;
    codes)
      $M 10 env -u PYTHONPATH DS_DEVICE=cpu OMP_NUM_THREADS=3 uv run python scripts/aerial/ds_mapdesc.py map --area "$AREA" \
        "${HM[@]}" --workers "$CW" > "$L/codes_$TAG.log" 2>&1
      tail -1 "$L/codes_$TAG.log"
      $M 10 $PY scripts/aerial/ds_box12k.py --area "$AREA" "${HM[@]}" > "$L/codes_box12k_$TAG.log" 2>&1
      tail -1 "$L/codes_box12k_$TAG.log" ;;
    stats)
      $PY scripts/aerial/maps_stats.py --area "$AREA" "${HM[@]}" > "$L/stats_$TAG.log" 2>&1; tail -3 "$L/stats_$TAG.log" ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac
done
echo "$(date '+%F %T') $AREA $TAG: done"
