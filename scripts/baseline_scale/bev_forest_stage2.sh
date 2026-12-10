#!/usr/bin/env bash
# BEVPlace++ forest training, stage 2 ("trained on the map session"): image caches of the seven map sessions, then
# one training per map session with the settings frozen in stage 1 (configs/forest/bevplace_frozen.json: start KITTI,
# learning rate 1e-4; 39 epochs for Wild-Places, 20 for DigiForests; the weights of the last epoch). Wild-Places first,
# the map of the development pair (V-03) first.
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
T=/home/leonard/git/ellipse-recog/scripts/tools
WP=(V-03 V-01 V-02 V-04)
DF=(c1_2023-03_exp11-c1 d2_2023-03_exp20-d2 m2_2023-03_exp04-m2)
for s in "${WP[@]}" "${DF[@]}"; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $T/mem_run.sh 10 nice -n 10 env -u PYTHONPATH uv run python \
    scripts/baseline_scale/bev_forest_train.py images --set "map:$s" --workers 4 || echo "images $s failed"
done
specs=()
for s in "${WP[@]}"; do specs+=("map_$s:map=$s:kitti:1e-4:39"); done
for s in "${DF[@]}"; do specs+=("map_$s:map=$s:kitti:1e-4:20"); done
bash scripts/baseline_scale/bev_forest_chain.sh 1 "${specs[@]}"
