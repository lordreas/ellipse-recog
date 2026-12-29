#!/usr/bin/env bash
# Reference rows of the devel engine (section 3 of docs/key_ablation_final.md); one job per lock.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
L=/home/leonard/git/ellipse-recog/scripts/tools
P="$D/py.sh"
E="$D/engine_ref.py"
$L/mem_run.sh 16 $L/gpu_lock.sh shared $P $E run --qset r03 --steps own
$L/mem_run.sh 16 $L/gpu_lock.sh shared $P $E run --qset n0526 --steps own
$L/mem_run.sh 16 $L/gpu_lock.sh shared $P $E null --qset k13
$L/mem_run.sh 16 $L/gpu_lock.sh shared $P $E null --qset r03
$L/mem_run.sh 16 $L/gpu_lock.sh shared $P $E null --qset n0526
$L/mem_run.sh 22 $L/gpu_lock.sh exclusive $P $E run --qset k13 --steps 100,x100
$L/mem_run.sh 22 $L/gpu_lock.sh exclusive $P $E run --qset n0526 --steps 100,x100
echo chain_engine done
