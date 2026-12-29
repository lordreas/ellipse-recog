#!/usr/bin/env bash
# Processor step: 4-point enumerations and stop-list rows of the joint-map parts (no GPU); one worker per query set
# (a part of 40 million quads needs about 10 GB).  chain_prep.sh <qset>
set -u
D="$(cd "$(dirname "$0")" && pwd)"
L=/home/leonard/git/ellipse-recog/scripts/tools
q=$1
for k in quad astro4 astro5; do
  $L/mem_run.sh 16 $D/py.sh $D/prep_parts.py --qset $q --variant ${k}_t8_r0.8_c256 --workers 1
done
echo chain_prep $q done
