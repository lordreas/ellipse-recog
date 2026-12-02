#!/usr/bin/env bash
# Graphics-processor build of MinkowskiEngine (EgoNN fine-tuning and inference with EGONN_DEVICE=cuda) in a NEW
# environment env/me_gpu; the processor environment env/me (env_me.sh, first-round rows) is not touched.
# The system has only g++ 13, whose libstdc++ clashes with the CUDA 12 C++ library ("std::__to_address is
# ambiguous" in coordinate_map_gpu.cu). This script installs g++ 12 from conda-forge in user space (micromamba under
# env/, no administrator rights) and uses it as host compiler (CXX -> setup.py CC -> nvcc -ccbin).
# The build runs in a copy of the patched source (third_party/MinkowskiEngine, patches of env_me.sh applied there).
# Run it as: scripts/tools/mem_run.sh 10 scripts/spires_baselines/env_me_gpu.sh
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
base="$main/data/work/demos/spires_baselines"
env="$base/env/me_gpu"
mm="$base/env/micromamba/bin/micromamba"
gxx="$base/env/gxx12"
src="$base/third_party/MinkowskiEngine"
bld="$base/env/me_gpu_build/MinkowskiEngine"
mkdir -p "$base/logs"
# 1. micromamba (static binary) and g++ 12 (conda-forge)
if [ ! -x "$mm" ]; then
  tmp="$(mktemp -d)"
  curl -sSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$tmp/mm.tar.bz2"
  tar -xjf "$tmp/mm.tar.bz2" -C "$tmp" bin/micromamba
  mkdir -p "$(dirname "$mm")"; mv "$tmp/bin/micromamba" "$mm"; rm -rf "$tmp"
fi
if [ ! -x "$gxx/bin/x86_64-conda-linux-gnu-g++" ]; then
  MAMBA_ROOT_PREFIX="$base/env/micromamba/root" "$mm" create -y -q -p "$gxx" -c conda-forge --override-channels \
      gxx_linux-64=12 gcc_linux-64=12
fi
# 2. Python environment (same packages as env/me)
if [ ! -x "$env/bin/python" ]; then
  uv venv -q -p 3.11 "$env"
  # torchvision: the augmentation of the EgoNN training (datasets/augmentation.py) imports it
  VIRTUAL_ENV="$env" uv pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  VIRTUAL_ENV="$env" uv pip install -q "numpy<2" ninja setuptools wheel scipy pandas open3d==0.19.0 \
      pytorch_metric_learning==2.8.1 pip
fi
# 3. Build in a copy of the patched source (the patches of env_me.sh must already be in $src)
[ -f "$src/PATCHES_spires_baselines.txt" ] || { echo "run env_me.sh first (source patches)"; exit 1; }
rm -rf "$bld"; mkdir -p "$(dirname "$bld")"; cp -a "$src" "$bld"; rm -rf "$bld/build"
# g++ 12 alone does not remove the error: "std::__to_address" is ambiguous because libstdc++ calls it unqualified in
# shared_ptr(unique_ptr&&) and argument-dependent lookup also finds cuda::std::__to_address (the map's value type is
# cuda::std::pair). Patch of the build copy only: the shared_ptr is made from the raw pointer and the deleter.
"$env/bin/python" -I - "$bld" <<'EOF'
import sys
from pathlib import Path
p = Path(sys.argv[1]) / 'src' / 'coordinate_map_gpu.cuh'
s = p.read_text()
old = """      m_map = map_type::create(
          compute_hash_table_size(size, m_hashtable_occupancy),
          m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);"""
new = """      auto up_map = map_type::create(
          compute_hash_table_size(size, m_hashtable_occupancy),
          m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);
      auto up_del = up_map.get_deleter();
      m_map = std::shared_ptr<map_type>(up_map.release(), up_del);  // spires_baselines: no shared_ptr(unique_ptr&&)"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
with open(Path(sys.argv[1]) / 'PATCHES_spires_baselines.txt', 'a') as f:
    f.write('src/coordinate_map_gpu.cuh (GPU build copy only): m_map = shared_ptr(create(...).release(), deleter) '
            'instead of the assignment from unique_ptr (std::__to_address ambiguous with cuda::std, CUDA 12.9)\n')
EOF
# the conda compiler has its own sysroot and does not search /usr/include: the system cblas headers are linked into
# a directory of their own (no other system header is put on the include path)
inc="$base/env/me_gpu_build/blas_include"; mkdir -p "$inc"
for h in cblas.h cblas_mangling.h cblas_f77.h cblas-netlib.h; do ln -sf "/usr/include/x86_64-linux-gnu/$h" "$inc/$h"; done
# setup.py turns --blas_library_dirs only into an rpath; the conda linker does not search /usr/lib: -L to a directory
# with a link to the system libblas, the system directory as rpath and rpath-link (dependencies of libblas)
lib="$base/env/me_gpu_build/blas_lib"; mkdir -p "$lib"
ln -sf "$(readlink -f /usr/lib/x86_64-linux-gnu/libblas.so)" "$lib/libblas.so"
export LDFLAGS="-L$lib -Wl,-rpath,/usr/lib/x86_64-linux-gnu -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu"
cd "$bld"
export CUDA_HOME=/usr/local/cuda-12.9 PATH="$env/bin:/usr/local/cuda-12.9/bin:$gxx/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=3
export CXX="$gxx/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$gxx/bin/x86_64-conda-linux-gnu-g++"
"$env/bin/python" setup.py install --blas=blas --force_cuda \
    --blas_include_dirs="$inc" --blas_library_dirs=/usr/lib/x86_64-linux-gnu > "$base/logs/me_gpu_build.log" 2>&1 || {
  grep -n -E "error|Error" "$base/logs/me_gpu_build.log" | grep -v -i warning | head -n 40; exit 1; }
cd /
"$env/bin/python" -I -c "import torch, MinkowskiEngine as ME; print('MinkowskiEngine', ME.__version__, torch.__version__, ME.is_cuda_available(), torch.cuda.get_device_name(0))"
