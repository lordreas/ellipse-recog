#!/usr/bin/env bash
# After venman_fetch.sh: prepare the four sequences, then the 12 Venman inter-session pairs with TreeLoc++ and the
# engine (frozen configs of the tune pair, no retuning), then the table. One process at a time, memory-limited.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=data/work/demos/forest/logs
PY="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python"
$PY scripts/forest/venman_pairs.py prepare > $L/venman_prepare.log 2>&1 || {
  echo "- $(date +'%Y-%m-%d %H:%M') Venman data downloaded, but preparing it failed (see logs/venman_prepare.log); pairs not run." >> data/work/demos/_status/forest.md; exit 1; }
for q in V01 V02 V03 V04; do for m in V01 V02 V03 V04; do
  [ $q = $m ] && continue
  tag=q${q:1}_m${m:1}; part=report; [ $tag = q04_m03 ] && part=tune
  $PY scripts/forest/venman_pairs.py pair --query $q --map $m > $L/venman_pair_$tag.log 2>&1 || { echo "$tag pair failed" >> $L/venman_failures.log; continue; }
  off=$(python3 -c "import json;print(*json.load(open('data/work/demos/forest/runs/venman/offset_$tag.json'))['offset'])")
  for c in tuned gravity; do n=rel_${c/gravity/grav}_$tag
    $PY scripts/forest/d3_treeloc.py --config configs/forest/d3_$c.toml --variant rel --mode inter --query $q --map $m \
      --part $part --offset $off --name $n > $L/$n.log 2>&1 || echo "$n failed" >> $L/venman_failures.log
  done
done; done
$PY scripts/forest/venman_pairs.py summary > $L/venman_summary.log 2>&1
{
  echo "- $(date +'%Y-%m-%d %H:%M') Venman 12 pairs done (automatic run after the download): table results/venman_pairs.csv, totals results/venman_pairs_totals.csv; failures (if any) in logs/venman_failures.log. Sequence check in runs/venman/prepare.json. Per pair (offset = map tree - query tree, m) and totals over the 11 report pairs (q04/m03 is the tune pair):"
  echo '  ```'
  cat $L/venman_summary.log | grep -v -i warn
  echo '  ```'
} >> data/work/demos/_status/forest.md
