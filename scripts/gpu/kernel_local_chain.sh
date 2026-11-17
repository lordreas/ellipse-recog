#!/usr/bin/env bash
# Local term of the decision without a line (variant): Glen Shields validation for the three methods, then the
# freeway (all sets) in the lead's order. Shared GPU lock. Run after the test of tests/test_gpu_scale.py passes.
set -u
cd "$(dirname "$0")/../.."
scripts/gpu/kernel_gs_ref.sh validation ours_gpu_tri_k_noline_local ours_gpu_tri_k_cap4m_noline_local ours_gpu_quad_k_noline_local
scripts/gpu/kernel_fw_runs.sh scale-k-fw-tri-k-cap4m-noline-local=ours_gpu_tri_k_cap4m_noline_local \
  scale-k-fw-tri-k-noline-local=ours_gpu_tri_k_noline_local scale-k-fw-quad-k-noline-local=ours_gpu_quad_k_noline_local
