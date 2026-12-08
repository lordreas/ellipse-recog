#!/usr/bin/env bash
# NCLT development check of the GPU front-end (docs/runtime_cuda.md section 10): U with the scanner values (the run
# lm_test2 of nclt_diag.py), extractor frontend_cuda with the corner step on the GPU; session 2012-05-26 against the map
# of 2012-01-15; no control (the control map is KITTI 00, a test sequence).
set -euo pipefail
cd "$(dirname "$0")/../.."
SET='{"landmarks": "frontend_cuda", "replace_params": true, "landmark_params": {"objects": {"max_footprint": 4.0, "min_extent_z": 0.25, "min_points": 4, "max_range": 100.0, "link_slope": 0.04, "ground_cell": 1.0}, "topview": {"gpu_corners": true}}, "lmrule": {"rule": "test2", "pick": "b", "radius": 0.3, "theta": -1000000000.0, "margin": -1000000000.0, "types": ["objects", "corners"]}, "engine": {"groups": 50}}'
scripts/runtime/run.sh shared "nclt_dev_${1:-gpufe}" scripts/lidar_benchmarks/nclt_diag.py lmrun --tag lm_test2_gpufe \
    --qseqs 2012-05-26 --kinds own --set "$SET"
