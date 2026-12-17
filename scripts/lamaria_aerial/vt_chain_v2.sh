#!/usr/bin/env bash
# Version 2 (frozen, vt_params_v2.json): held-out rows with cells, then the single run on the test runs (all rows).
cd "$(dirname "$0")"
O=/home/leonard/git/ellipse-recog/data/work/demos/lamaria_votetime
H="sequence_1_19 R_12_10cp"
T="R_13_15cp sequence_1_20"
D="sequence_2_11 R_11_5cp"
for ev in gc gfbc; do for s in $D $H; do echo "./run_vt.sh 5 vt_run.py --seq $s --tag V1_$ev --ev $ev"; done; done \
  | xargs -P 4 -I{} bash -c "{} >> $O/logs/v2.log 2>&1"
./run_vt.sh 8 vt_eval.py --seqs $D $H --tags V1_g V1_gf V1_gb V1_gc V1_gfb V1_gfbc U_truth60 B_fixes B_fitall B_fit60 B_G1c B_G1f B_G2c B_G2f --out v2 > $O/eval_v2.txt 2>&1
echo HELD_V2_DONE
# test runs: queries with the frozen code, one run
./run_vt.sh 8 vt_prep.py $T
./run_vt.sh 6 vt_base.py --seq $T
for ev in g gf gb gc gfb gfbc; do for s in $T; do echo "./run_vt.sh 5 vt_run.py --seq $s --tag V1_$ev --ev $ev"; done; done \
  | xargs -P 4 -I{} bash -c "{} >> $O/logs/test.log 2>&1"
./run_vt.sh 8 vt_eval.py --seqs $D $H $T --upper --tags V1_g V1_gf V1_gb V1_gc V1_gfb V1_gfbc B_fixes B_fitall B_fit60 B_G1c B_G1f B_G2c B_G2f --out all > $O/eval_all.txt 2>&1
echo CHAIN_V2_DONE
