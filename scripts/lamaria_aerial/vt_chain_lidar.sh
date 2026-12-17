#!/usr/bin/env bash
# LiDAR-only map rows: versions 1 and 2 with the outline of the LiDAR building mask in place of the cadastral walls
# (frozen parameters, not re-tuned), all six runs once.
cd "$(dirname "$0")"
O=/home/leonard/git/ellipse-recog/data/work/demos/lamaria_votetime
S="sequence_2_11 R_11_5cp sequence_1_19 R_12_10cp R_13_15cp sequence_1_20"
for ev in gfb gfbc; do for s in $S; do echo "./run_vt.sh 5 vt_run.py --seq $s --tag L_$ev --ev $ev --set walls=lidar"; done; done \
  | xargs -P 4 -I{} bash -c "{} >> $O/logs/lidar.log 2>&1"
./run_vt.sh 8 vt_eval.py --seqs $S --tags L_gfb L_gfbc V1_g V1_gfb V1_gfbc --out lidar > $O/eval_lidar.txt 2>&1
echo CHAIN_LIDAR_DONE
