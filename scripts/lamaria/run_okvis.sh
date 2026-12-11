#!/bin/bash
# OKVIS2-X (okvis_app_export) on one LaMAria training sequence in the pinhole ASL form.
# Usage: scripts/lamaria/run_okvis.sh <sequence> <vio|lc|log> [tag] [auto|zero] [component-sequence ...]
#   vio: no loop closure; lc: OKVIS loop closures applied; log: VIO with the loop-closure log of the OKVIS front-end
#   (environment OKVIS_LC_LOG, scripts/lamaria/okvis_lc_log.patch): nothing is applied, every DBoW candidate verified
#   against the past (at least 60 s older) and against the loaded components is written to raw/lc_log.csv.
#   tag: output folder <mode><tag>; accelerometer bias of okvis_config.py; components: the saved maps
#   (raw/final_map.g2o of the vio run) of other sequences, loaded for the multi-session recognition (mode log).
# Output: data/work/demos/lamaria/okvis/<sequence>/<mode><tag>/raw/ of the main checkout; a new folder is created on the
# external drive (/media/leonard/T9/ellipse-recog/work/lamaria/okvis/...) and linked there.
# Binary: external/okvis2-x/build/minimal/okvis_app_export of this checkout (scripts/lamaria/build_okvis.sh), else the
# main checkout's. Start through scripts/tools/mem_run.sh and scripts/tools/gpu_lock.sh shared.
set -e
SEQ=$1
MODE=${2:-vio}
TAG=${3:-}
BIAS=${4:-auto}
shift 4 2>/dev/null || shift $#
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
BIN=$REPO/external/okvis2-x/build/minimal/okvis_app_export
[ -x "$BIN" ] || BIN=$MAIN/external/okvis2-x/build/minimal/okvis_app_export
DATA=$MAIN/data/datasets/lamaria/training/$SEQ/asl_folder/$SEQ/aria
LINK=$MAIN/data/work/demos/lamaria/okvis/$SEQ/$MODE$TAG
if [ ! -e "$LINK" ]; then
  T9=/media/leonard/T9/ellipse-recog/work/lamaria/okvis/$SEQ/$MODE$TAG
  mkdir -p "$T9" "$(dirname "$LINK")"
  ln -s "$T9" "$LINK"
fi
OUT=$(readlink -f "$LINK")
mkdir -p "$OUT/raw"
CFG_MODE=$MODE
[ "$MODE" = log ] && CFG_MODE=vio
"$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/okvis_config.py" "$SEQ" --mode "$CFG_MODE" --acc-bias "$BIAS" --out "$OUT/okvis.yaml"
COMPS=()
for c in "$@"; do
  COMPS+=("$MAIN/data/work/demos/lamaria/okvis/$c/vio/raw/final_map.g2o")
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ "$MODE" = log ]; then
  export OKVIS_LC_LOG=$OUT/raw/lc_log.csv
  echo "binary $BIN; components: $*" > "$OUT/raw/lc_log_info.txt"
fi
cd "$OUT/raw"
/usr/bin/time -v "$BIN" "$OUT/okvis.yaml" "$DATA" "$OUT/raw" 10 "${COMPS[@]}" > "$OUT/raw/okvis.log" 2>&1
if [ "$MODE" = log ]; then   # outputs the log runs do not need (own run folder only)
  rm -f "$OUT/raw/full_graph_jacobian.bin" "$OUT/raw/full_graph_jacobian_noloss.bin"
fi
echo "$SEQ $MODE$TAG done: $(ls "$OUT/raw" | wc -l) files"
