#!/usr/bin/env bash
# UniLGL (Shen et al., IEEE T-RO 2026; github.com/shenhm516/UniLGL) as a baseline: code at a recorded commit, its own
# Python environment and the C++ module pcd_utils of the repository (docs/baseline_unilgl.md section 1).
#   scripts/tools/mem_run.sh 10 scripts/unilgl/setup_env.sh
# Everything goes under data/work/envs/unilgl of the main checkout:
#   code/UniLGL-<commit>.tar.gz, code/src/UniLGL-<commit>/   the authors' code (read only; codeload archive of the commit)
#   venv/                                                   Python 3.12, torch 2.9.1 (CUDA 12.8 wheels; the RTX 5090
#                                                           needs CUDA 12.8 or newer, the README's index), numpy, scipy,
#                                                           laspy and lazrs (the authors' LAZ storage of the map clouds)
#   build/pcd_utils/                                        copy of the repository's utils/ (C++: voxel filter, top-view
#                                                           images, match filter, 3-D matches and GNC-TLS solver), built
#                                                           with the system Eigen 3, OpenCV 4.6, TBB, BLAS / LAPACK
#   ckpt/checkpoint_epoch_19.pth.tar                        the released weights: NOT fetched by this script (the NTU
#                                                           data repository asks for a guestbook form, rule 10); the user
#                                                           places the file there; md5 of the repository page below
# Not installed: faiss-gpu (conda only). The two exhaustive searches of the authors' evaluation (faiss IndexFlatL2 of
# the global descriptors, GpuIndexFlatL2 of the local features) are done with torch in the adapter (same squared L2
# distances, same nearest neighbour).
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
E="$main/data/work/envs/unilgl"
COMMIT=5ef85a8c3ec028edf3eca28d8e48c146c70df48a
SHA256=81481ab500b973fab314ea85c044fff24c44f1960c28c4915d9d07ddba90b9b9
CKPT_MD5=8290e35f6a6d854e5cd2396fe23e7650
mkdir -p "$E/code" "$E/ckpt" "$E/build"
tgz="$E/code/UniLGL-${COMMIT:0:7}.tar.gz"
if [ ! -f "$tgz" ]; then
  curl -sSL -A generic-client -o "$tgz" "https://codeload.github.com/shenhm516/UniLGL/tar.gz/$COMMIT"
fi
echo "$SHA256  $tgz" | sha256sum -c -
src="$E/code/src/UniLGL-$COMMIT"
[ -d "$src" ] || { mkdir -p "$E/code/src"; tar -xzf "$tgz" -C "$E/code/src"; }
if [ ! -x "$E/venv/bin/python" ]; then
  uv venv -q -p 3.12 "$E/venv"
  VIRTUAL_ENV="$E/venv" uv pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
  VIRTUAL_ENV="$E/venv" uv pip install -q numpy==2.2.6 scipy==1.16.3 pandas pyarrow laspy==2.6.1 lazrs==0.7.0 \
      pybind11 scikit-build-core cmake ninja pip
fi
if ! "$E/venv/bin/python" -c "import pcd_utils" 2>/dev/null; then
  rm -rf "$E/build/pcd_utils"; cp -a "$src/utils" "$E/build/pcd_utils"
  # CMake of the system: OpenCV, Eigen3, TBB, BLAS, LAPACK (Ubuntu 24.04 packages, no administrator step needed)
  VIRTUAL_ENV="$E/venv" uv pip install -q --no-build-isolation "$E/build/pcd_utils"
fi
"$E/venv/bin/python" - <<'EOF'
import torch, pcd_utils, numpy, laspy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(),
      'numpy', numpy.__version__, 'laspy', laspy.__version__, 'pcd_utils', pcd_utils.__file__)
EOF
ck="$E/ckpt/checkpoint_epoch_19.pth.tar"
if [ -f "$ck" ]; then
  echo "checkpoint md5 $(md5sum "$ck" | cut -d' ' -f1) (expected $CKPT_MD5)"
else
  echo "checkpoint missing: $ck (fetch it from the NTU data repository link of the README; guestbook form)"
fi
