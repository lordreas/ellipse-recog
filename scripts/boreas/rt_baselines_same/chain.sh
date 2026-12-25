#!/usr/bin/env bash
# Joined-scan Road Trip baselines (docs/boreas_rt_baselines_same.md). One worker per call, items in order:
#   map:ROUTE    the joined map in parts of RTBS_KF_PART keyframes (one job per part), then the merge
#   q:ROUTE      every query chunk of the route (drives on the T9 drive, odometry A complete, no rows yet)
#   qnas:ROUTE   the same for the drives that are only on the lab NAS
# Worker type: main = BEVPlace++ and Scan Context (repository environment); egonn = EgoNN (env/me_gpu, ground cut
# -1.9 m as scripts/boreas/rt_baselines). Each job: shared GPU lock, scripts/tools/mem_run.sh MEM GB, 1 thread; jobs
# are kept under 30 min (chunks of 1,500 queries, map parts of 2,500 keyframes).
#   TAG=x MEM=4 scripts/boreas/rt_baselines_same/chain.sh main|egonn item ...
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
M=/home/leonard/git/ellipse-recog
w="$1"; shift
log="$M/data/work/demos/boreas_rt_baselines_same/chain_$w${TAG:-}.log"
mkdir -p "$(dirname "$log")"
cd "$here"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$w" = main ]; then
  export RTB_METHODS="bevplace sc"
  run() { "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" "${MEM:-4}" env -u PYTHONPATH \
            "$M/.venv/bin/python" rtbs.py "$@"; }
else
  export RTB_METHODS=egonn
  run() { "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" "${MEM:-3}" env -u PYTHONPATH \
            PYTHONPATH="$M/src" EGONN_DEVICE=cuda EGONN_THREADS=1 \
            "$M/data/work/demos/spires_baselines/env/me_gpu/bin/python" rtbs.py "$@"; }
fi
py() { env -u PYTHONPATH "$M/.venv/bin/python" rtbs.py "$@" 2>/dev/null; }
job() { run "$@" < /dev/null >> "$log.out" 2>&1; echo "$(date '+%F %T') exit $?: $*" >> "$log"; }
echo "$(date '+%F %T') start $w: $*" >> "$log"
for item in "$@"; do
  kind="${item%%:*}"; r="${item#*:}"
  case "$kind" in
    map)
      n=$(py mapparts "$r")
      for k in $(seq 0 $((n - 1))); do job mappart "$r" "$k"; done   # parts with a .done marker are skipped
      job mapmerge "$r" ;;
    q|qnas)
      flag=""; [ "$kind" = qnas ] && flag="--nas"
      # several workers may share a route: each piece is claimed once (mkdir is atomic)
      cl="$M/data/work/demos/boreas_rt_baselines_same/claims/$w"; mkdir -p "$cl"
      py list $flag "$r" | while read -r route key piece; do
        mkdir "$cl/${key}__$piece" 2>/dev/null || continue
        job query "$route" "$key" "$piece"
      done
      py mergerows ;;
  esac
done
echo "$(date '+%F %T') end $w" >> "$log"
