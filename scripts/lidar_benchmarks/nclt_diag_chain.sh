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
BEST=$(python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1]))['set']))" \
       "/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/nclt_diag/best/config.json")
[ -n "${STATS:-}" ] && ./job.sh nclt_diag_stats shared nclt_diag.py stats --tag best --set "$BEST"
for t in ${LMRUN:-}; do              # rule runs (follow-up of docs/nclt_diagnosis.md): best values + lmrule, list of 50
  case "$t" in
    lm_test2) L='{"rule":"test2","pick":"b","radius":0.3,"theta":-1e9,"margin":-1e9,"types":["objects","corners"]}' ;;
    lm_llr_a) L='{"rule":"llr","pick":"b","eps":0.999999,"types":["objects","corners"],"stats":{"objects":{"sigma":0.332,"p_d":0.512,"two_d":false},"corners":{"sigma":0.223,"p_d":0.776,"two_d":true}}}' ;;  # stats of 2012-05-26
    lm_llr_b) L='{"rule":"llr","pick":"b","eps":0.999999,"types":["objects","corners"],"stats":{"objects":{"sigma":0.342,"p_d":0.448,"two_d":false},"corners":{"sigma":0.230,"p_d":0.712,"two_d":true}}}' ;;  # stats of 2012-08-20
    lm_llr_frozen) L='{"rule":"llr","pick":"b","eps":1e-4,"types":["objects","corners"],"stats":{"objects":{"sigma":0.342,"p_d":0.448,"two_d":false},"corners":{"sigma":0.230,"p_d":0.712,"two_d":true}}}' ;;  # configs/lidar_benchmarks/nclt_scanner.toml rows.llr_scanner
  esac
  S=$(python3 -c "import json,sys;s=json.loads(sys.argv[1]);s['lmrule']=json.loads(sys.argv[2]);s.setdefault('engine',{})['groups']=50;print(json.dumps(s))" "$BEST" "$L")
  ./job.sh "nclt_diag_$t" shared nclt_diag.py lmrun --tag "$t" --set "$S" --qseqs "${QSEQS:-2012-05-26,2012-08-20}"
done
echo chain done
