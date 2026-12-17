#!/usr/bin/env bash
# Version 1 (frozen, commit 43664058): ablation on development and held-out runs, baselines, upper bound, evaluation.
cd "$(dirname "$0")"
O=/home/leonard/git/ellipse-recog/data/work/demos/lamaria_votetime
S="sequence_2_11 R_11_5cp sequence_1_19 R_12_10cp"
./run_vt.sh 8 vt_prep.py sequence_1_19 R_12_10cp
./run_vt.sh 6 vt_base.py --seq $S
for ev in g gf gb gfb; do for s in $S; do echo "./run_vt.sh 5 vt_run.py --seq $s --tag V1_$ev --ev $ev"; done; done \
  | xargs -P 4 -I{} bash -c "{} >> $O/logs/v1.log 2>&1"
./run_vt.sh 8 vt_eval.py --seqs $S --upper --tags V1_g V1_gf V1_gb V1_gfb B_fixes B_fitall B_fit60 B_G1c B_G1f B_G2c B_G2f --out v1 > $O/eval_v1.txt 2>&1
echo CHAIN_V1_DONE
