#!/usr/bin/env bash
# Stop list (map_select) in the kernel method and the combined variant: Glen Shields validation (identity of the
# stop list with the line; combined), Glen Shields test (combined), then the freeway (combined) after the
# local-term freeway runs. Shared GPU lock.
set -u
cd "$(dirname "$0")/../.."
scripts/gpu/kernel_gs_ref.sh validation ours_gpu_tri_k_stop ours_gpu_tri_comb
scripts/gpu/kernel_gs_ref.sh test ours_gpu_tri_comb
until grep -q "quad-k-noline-local exit" data/work/demos/scale/kernels/logs/local_chain.log; do sleep 30; done
scripts/gpu/kernel_fw_runs.sh scale-k-fw-tri-comb=ours_gpu_tri_comb
