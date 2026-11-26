#!/usr/bin/env bash
# Learned-retrieval baseline, B5: timing runs, all under ONE exclusive GPU lock (a few minutes):
#   /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh exclusive scripts/aerial/lr_time_all.sh \
#       > data/work/demos/aerial/baselines/lr/logs/time_all.log 2>&1
# 1. descriptor and retrieval per map size, database resident on the GPU (MegaLoc, DINOv2-GeM): lr_timing.py;
# 2. RoMa and SuperPoint + LightGlue on 100 pairs of the K = 20 list (pairs_time.npz, made by lr_pairs_time below).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
ROMA=/home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python
T=/home/leonard/git/ellipse-recog/data/work/demos/aerial/baselines/lr/time
mkdir -p $T
$PY scripts/aerial/lr_timing.py --model megaloc
$PY scripts/aerial/lr_timing.py --model dino_gem
rm -f $T/out_time.npz $T/lg_time.npz
scripts/tools/mem_run.sh 8 $ROMA -I scripts/aerial/lr_match.py $T/pairs_time.npz $T/out_time.npz
$PY scripts/aerial/lr_match_lg.py $T/pairs_time.npz $T/lg_time.npz --nrot 4
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
uptime
