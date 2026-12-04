#!/usr/bin/env bash
# Step 2 of docs/nclt_diagnosis.md: one change at a time from the car values, development sample only.
cd "$(dirname "$0")"
export CORES=0-3 OMP_NUM_THREADS=4
OBJ='{"max_footprint":4.0,"min_extent_z":0.25,"min_points":6,"max_range":100.0}'
r() { ./job.sh "nclt_diag_$1" shared nclt_diag.py run --tag "$1" --set "$2" ${3:-}; }
for t in ${TAGS:-link04 minpts4 minr1 maxr50 gcell4 gcell1 tv sm5}; do
  case "$t" in
    link04) r $t '{"landmark_params":{"link_slope":0.04}}' ;;
    minpts4) r $t '{"landmark_params":{"min_points":4}}' ;;
    minr1) r $t '{"landmark_params":{"min_range":1.0}}' ;;
    maxr50) r $t '{"landmark_params":{"max_range":50.0}}' ;;
    gcell4) r $t '{"landmark_params":{"ground_cell":4.0}}' ;;
    gcell1) r $t '{"landmark_params":{"ground_cell":1.0}}' ;;
    tv) r $t '{"landmarks":"frontend_cuda","replace_params":true,"landmark_params":{"objects":'"$OBJ"',"topview":{}}}' ;;
    best|best_sm5|best_tv30)
      O='{"max_footprint":4.0,"min_extent_z":0.25,"min_points":4,"max_range":100.0,"link_slope":0.04,"ground_cell":1.0}'
      TV='{}'; [ "$t" = best_tv30 ] && TV='{"max_range":30.0}'
      x=""; [ "$t" = best_sm5 ] && x="--submap 5"
      r $t '{"landmarks":"objects_topview","replace_params":true,"landmark_params":{"objects":'"$O"',"topview":'"$TV"'}}' "$x" ;;
    obj) r $t '{"landmark_params":{"min_points":4,"link_slope":0.04,"ground_cell":1.0}}' ;;
    sm5) r $t '{}' "--submap 5" ;;
    *) r $t "$SET" "${EXTRA:-}" ;;
  esac
done
for CHECK in ${CHECK:-}; do          # control and KITTI reference of tags: CHECK="<tag> ..."
  S=$(python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1]))['set']))" \
      "/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/nclt_diag/$CHECK/config.json")
  ./job.sh "nclt_diag_${CHECK}_control" shared nclt_diag.py control --tag "$CHECK" --set "$S"
  [ -n "${KITTI:-}" ] && ./job.sh "nclt_diag_kitti_${CHECK}" shared nclt_diag.py kitti --tag "$CHECK" --set "$S"
done
echo chain done
