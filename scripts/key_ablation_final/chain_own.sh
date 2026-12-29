#!/usr/bin/env bash
# Own maps: map-only step and queries of every key on k13, n0526, r03 (shared GPU lock, one job per lock).
set -u
D="$(cd "$(dirname "$0")" && pwd)"
L=/home/leonard/git/ellipse-recog/scripts/tools
P="$D/py.sh"
R="$D/run_final.py"
KEYS="${KEYS:-tri5 pair tri3 sides quad astro4 astro5}"
for k in $KEYS; do
  for q in k13 n0526 r03; do
    v=${k}_t8_r0.8_c256
    $L/mem_run.sh 20 $L/gpu_lock.sh shared $P $R run --qset $q --steps own --variant $v
    $L/mem_run.sh 20 $L/gpu_lock.sh shared $P $R null --qset $q --variant $v
  done
done
echo chain_own done
