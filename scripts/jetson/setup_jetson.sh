#!/usr/bin/env bash
# Virtual environment of the Jetson run time bench (docs/jetson_runtime.md). Runs ON the Jetson, inside
# ~/ellipse-recog-bench only: a user-local uv binary, a venv on the system Python 3.10 (the only Python with a CUDA
# torch wheel for JetPack 6), torch from the Jetson AI Lab index (jp6/cu126; uv gives the extra index priority), cupy-cuda12x. No sudo, no system change.
#   ssh jetson 'bash -s' < scripts/jetson/setup_jetson.sh
set -euo pipefail
B=~/ellipse-recog-bench
mkdir -p $B/bin && cd $B
export UV_CACHE_DIR=$B/.uv-cache UV_PYTHON_INSTALL_DIR=$B/.uv-python CUPY_CACHE_DIR=$B/cupy_cache
if [ ! -x bin/uv ]; then
    curl -LsSf https://github.com/astral-sh/uv/releases/download/0.9.5/uv-aarch64-unknown-linux-gnu.tar.gz \
        | tar xz -C bin --strip-components=1
fi
bin/uv --version
[ -d venv ] || bin/uv venv -q --python /usr/bin/python3.10 venv
. venv/bin/activate
bin/uv pip install -q --reinstall-package torch --index-url https://pypi.org/simple \
    --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple \
    "torch==2.8.0" "cupy-cuda12x==13.6.0" "numpy<2" scipy pandas pyarrow tomli psutil \
    small-gicp cloth-simulation-filter
python - <<'E'
import torch, cupy, numpy, scipy, sys, small_gicp, CSF
print(sys.version.split()[0], 'torch', torch.__version__, torch.cuda.is_available(), torch.version.cuda,
      'cupy', cupy.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)
print(cupy.arange(4).sum(), torch.ones(3, device='cuda').sum().item())
E
g++ --version | head -1
du -sh $B
