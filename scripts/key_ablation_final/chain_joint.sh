#!/usr/bin/env bash
# Joint maps (100 km with and without the own map) of k13 and n0526: queries of every key. Shared GPU lock for every
# job (answers do not depend on the lock; other agents share the GPU), a pause of 60 s after each job so that waiting
# jobs can enter; the 4-point tables (up to 20 GB host memory) run one at a time. The 4-point part tables are
# prepared on the processor first, outside the lock.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
L=/home/leonard/git/ellipse-recog/scripts/tools
P="$D/py.sh"
R="$D/run_final.py"
KEYS="${KEYS:-tri5 pair tri3 sides quad astro4 astro5}"
for k in $KEYS; do
  for q in k13 n0526; do
    v=${k}_t8_r0.8_c256
    [ -e /media/leonard/T9/ellipse-recog/key_ablation_final/runs/$q/x100/$v.jsonl ] && continue
    case $k in quad|astro4|astro5) $L/mem_run.sh 16 $P $D/prep_parts.py --qset $q --variant $v --workers 1 ;; esac
    $L/mem_run.sh 22 $L/gpu_lock.sh shared $P $R run --qset $q --steps 100,x100 --variant $v
    sleep 60
  done
done
echo chain_joint done
