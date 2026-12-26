#!/usr/bin/env bash
# Map-size study with statistics a robot can have (docs/proof/scale_statistics.md), all jobs in one chain:
# samples of every joint map (processor), map-only step of the sampled views (GPU, shared lock, chunks of at most
# 15,000 views), then the table. Ends with the line "chain done" in the chain log.
set -uo pipefail
repo=/home/leonard/git/ellipse-recog
logs=$repo/data/work/demos/scale_stats/logs
mkdir -p "$logs"
cd "$repo"
run() {   # memory GB, lock (none|shared), log name, arguments of scale_stats.py
  local gb="$1" lock="$2" name="$3"; shift 3
  echo "$(date '+%F %T') start $name" >> "$logs/chain.log"
  if [ "$lock" = none ]; then
    scripts/tools/mem_run.sh "$gb" env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python -u scripts/proof/scale_stats.py "$@" \
      >> "$logs/$name.log" 2>&1
  else
    scripts/tools/mem_run.sh "$gb" env -u PYTHONPATH OMP_NUM_THREADS=2 scripts/tools/gpu_lock.sh "$lock" \
      uv run python -u scripts/proof/scale_stats.py "$@" >> "$logs/$name.log" 2>&1
  fi
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/chain.log"
}
declare -A STEPS=( [t_kitti00]="j10 j30 j100 j316 j1000" [t_dcc02]="j10 j30 j100 j316 j1000"
                   [t_nclt0204]="j10 j30 j100 j316 j1000" [k13]="10 30 100" [n0526]="10 30 100" )
SETS="t_kitti00 t_dcc02 t_nclt0204 k13 n0526"
if [ "${1:-all}" != table ]; then
  for q in $SETS; do run 14 none "plan_$q" plan --qset "$q" --steps "$(echo ${STEPS[$q]} | tr ' ' ',')"; done
  for q in $SETS; do
    for st in ${STEPS[$q]}; do
      n=$(env -u PYTHONPATH uv run python scripts/proof/scale_stats.py nchunk --qset "$q" --step "$st" 2>/dev/null | tail -1)
      for ((i = 0; i < n; i++)); do run 16 shared "null_${q}_$st" null --qset "$q" --step "$st" --chunk "$i/$n"; done
    done
  done
fi
run 12 none table table
df -h /media/leonard/T9 | tail -1 >> "$logs/chain.log"
echo "$(date '+%F %T') chain done" >> "$logs/chain.log"
