#!/usr/bin/env bash
# Runs ON the Jetson. The torch wheel of jp6/cu126 calls cusolverDnXsyevBatched (torch.linalg.eigh on the GPU, used
# by the scale space front-end); the system cuSOLVER of JetPack 6.2 (CUDA 12.6, libcusolver 11.6.4) lacks it. Fix by
# the environment only: a newer cuSOLVER wheel inside the venv, put first on the library path of the bench
# (jetson_all.sh reads lib_path.txt). Nothing outside ~/ellipse-recog-bench changes.
#   ssh jetson 'bash -s' < scripts/jetson/cusolver_fix.sh
set -euo pipefail
B=~/ellipse-recog-bench
cd $B
export UV_CACHE_DIR=$B/.uv-cache CUPY_CACHE_DIR=$B/cupy_cache
. venv/bin/activate
bin/uv pip install -q --index-url https://pypi.org/simple "nvidia-cusolver-cu12==${CUSOLVER:-11.7.3.90}" 2>&1 | tail -3
L=$(python -c "import nvidia, os; print(':'.join(os.path.join(nvidia.__path__[0], d, 'lib') for d in sorted(os.listdir(nvidia.__path__[0])) if os.path.isdir(os.path.join(nvidia.__path__[0], d, 'lib'))))")
echo "$L" > $B/lib_path.txt
export LD_LIBRARY_PATH=$L:${LD_LIBRARY_PATH:-}
python - <<'E'
import torch
H = torch.randn(1000, 3, 3, device='cuda', dtype=torch.float64)
H = H + H.transpose(1, 2)
ev, evec = torch.linalg.eigh(H)
ec, _ = torch.linalg.eigh(H.cpu())
print('eigh on GPU ok; largest difference to the processor', float((ev.cpu() - ec).abs().max()))
E
pip list 2>/dev/null | grep -i nvidia
