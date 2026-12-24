#!/usr/bin/env bash
# BEVPlace++ and Scan Context on the Boreas Road Trip (docs/boreas_rt_baselines.md): maps, then every query drive,
# one GPU-lock hold per piece (shared; the freeway pieces exclusive: map of 20,011 keyframes above 4 GB of GPU memory).
#   scripts/boreas/rt_baselines/chain.sh [route ...]      (default: every route; pieces with output are skipped)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
py="$main/.venv/bin/python"
log="$main/data/work/demos/boreas_rt_baselines/chain.log"
mkdir -p "$(dirname "$log")"
cd "$here"
routes=("$@"); [ ${#routes[@]} -eq 0 ] && routes=(short glen l0806 l1204 farm l0718 freeway)
job() {   # job <mode> args...
  local mode="$1"; shift
  "$main/scripts/tools/gpu_lock.sh" "$mode" "$main/scripts/tools/mem_run.sh" 8 \
    env -u PYTHONPATH OMP_NUM_THREADS=4 "$py" rtb.py "$@" < /dev/null >> "$log" 2>&1 || echo "$(date '+%F %T') FAIL $*" >> "$log"
}
echo "$(date '+%F %T') chain start: ${routes[*]}" >> "$log"
for r in "${routes[@]}"; do
  mode=shared; [ "$r" = freeway ] && mode=exclusive
  job "$mode" map "$r"
  env -u PYTHONPATH "$py" rtb.py list 2>/dev/null | awk -v r="$r" '$1 == r' | while read -r route key drive; do
    job "$mode" query "$route" "$key" "$drive"
  done
done
echo "$(date '+%F %T') chain end" >> "$log"
