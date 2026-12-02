#!/usr/bin/env bash
# Separate environment for the MinkowskiEngine baselines (EgoNN, MinkLoc3Dv2): Python 3.11, PyTorch 2.7.1 with
# CUDA 12.8 (first release with the RTX 5090, sm_120), MinkowskiEngine master (02fc608) built with CUDA 12.9 and
# the include patches that CUDA 12 needs (recorded in third_party/MinkowskiEngine/PATCHES_spires_baselines.txt).
# Nothing of the repository environment (pyproject.toml, uv.lock) is changed.
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
base="$main/data/work/demos/spires_baselines"
env="$base/env/me"
me="$base/third_party/MinkowskiEngine"
if [ ! -x "$env/bin/python" ]; then
  uv venv -q -p 3.11 "$env"
  VIRTUAL_ENV="$env" uv pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
  VIRTUAL_ENV="$env" uv pip install -q "numpy<2" ninja setuptools wheel scipy pandas open3d==0.19.0 \
      pytorch_metric_learning==2.8.1
fi
if [ ! -f "$me/PATCHES_spires_baselines.txt" ]; then
  "$env/bin/python" -I - "$me" <<'EOF'
import sys
from pathlib import Path
root = Path(sys.argv[1])
patches = {
    'src/convolution_kernel.cuh': ['#include <thrust/execution_policy.h>'],
    'src/coordinate_map_gpu.cu': ['#include <thrust/unique.h>', '#include <thrust/remove.h>'],
    'src/spmm.cu': ['#include <thrust/execution_policy.h>', '#include <thrust/reduce.h>', '#include <thrust/sort.h>'],
    'src/3rdparty/concurrent_unordered_map.cuh': ['#include <thrust/execution_policy.h>'],
}
log = []
for f, incs in patches.items():
    p = root / f
    lines = p.read_text().split('\n')
    i = next(k for k, l in enumerate(lines) if l.startswith('#include'))
    lines[i:i] = incs
    p.write_text('\n'.join(lines))
    log.append(f'{f}: added {incs}')
(root / 'PATCHES_spires_baselines.txt').write_text('\n'.join(log) + '\n')
print('\n'.join(log))
EOF
fi
cd "$me"
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=3
"$env/bin/python" setup.py install --blas=blas --force_cuda 2>&1 | tail -n 40
cd /
"$env/bin/python" -I -c "import torch, MinkowskiEngine as ME; print('MinkowskiEngine', ME.__version__, torch.__version__, torch.cuda.get_device_name(0))"
