#!/usr/bin/env bash
# Second pass (docs/boreas_rt_baselines.md): EgoNN (graphics-processor build, environment env/me_gpu; shared GPU lock)
# and BTC (released core, processor only) on the same maps and queries; one job at a time, 8 GB per job.
#   scripts/boreas/rt_baselines/chain2.sh [method ...]     (default: egonn btc; pieces with output are skipped)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
py="$main/.venv/bin/python"
pye="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"
log="$main/data/work/demos/boreas_rt_baselines/chain.log"
cd "$here"
methods=("$@"); [ ${#methods[@]} -eq 0 ] && methods=(egonn btc)
routes=(short glen l0806 l1204 farm l0718 freeway)
job() {   # job <method> args...
  local m="$1"; shift
  if [ "$m" = egonn ]; then
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH PYTHONPATH="$main/src" \
      RTB_METHODS=egonn EGONN_DEVICE=cuda EGONN_THREADS=4 OMP_NUM_THREADS=4 "$pye" rtb.py "$@" < /dev/null >> "$log" 2>&1
  else
    "$main/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH RTB_METHODS="$m" OMP_NUM_THREADS=4 "$py" rtb.py "$@" \
      < /dev/null >> "$log" 2>&1
  fi || echo "$(date '+%F %T') FAIL $m $*" >> "$log"
}
echo "$(date '+%F %T') chain2 start: ${methods[*]}" >> "$log"
for m in "${methods[@]}"; do
  for r in "${routes[@]}"; do
    job "$m" map "$r"
    env -u PYTHONPATH "$py" rtb.py list 2>/dev/null | awk -v r="$r" '$1 == r' | while read -r route key drive; do
      job "$m" query "$route" "$key" "$drive"
    done
  done
done
echo "$(date '+%F %T') chain2 end" >> "$log"
