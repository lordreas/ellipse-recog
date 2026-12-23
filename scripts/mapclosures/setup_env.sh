#!/usr/bin/env bash
# MapClosures baseline environment (docs/baseline_mapclosures.md section 1). Everything under data/work/mapclosures of
# the main checkout; the repository environment is not changed.
#   venv/   Python 3.12: map_closures 2.2.0 and kiss-icp 1.3.0 (PyPI, the authors' release), pybind11, small_gicp
#   src/    github.com/PRBonn/MapClosures at tag v2.2.0 (95920fa5)
#   build/  mc_bench (scripts/mapclosures/native): the authors' C++ library of v2.2.0 built by their CMake
#           (OpenCV 4.11, Sophus 1.24.6, srrg_hbst fetched as in their release) and the benchmark binding
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
E="$main/data/work/mapclosures"
mkdir -p "$E"
if [ ! -x "$E/venv/bin/python" ]; then
  env -u PYTHONPATH uv venv -q -p 3.12 "$E/venv"
  env -u PYTHONPATH VIRTUAL_ENV="$E/venv" uv pip install -q map_closures==2.2.0 kiss-icp==1.3.0 pybind11 small_gicp
fi
[ -d "$E/src/MapClosures" ] || git clone -q https://github.com/PRBonn/MapClosures.git "$E/src/MapClosures"
git -C "$E/src/MapClosures" checkout -q v2.2.0
mkdir -p "$E/build"
cd "$E/build"
env -u PYTHONPATH cmake "$main/scripts/mapclosures/native" -DMC_SRC="$E/src/MapClosures" \
  -DPython_EXECUTABLE="$E/venv/bin/python" -Dpybind11_DIR="$("$E/venv/bin/python" -c 'import pybind11; print(pybind11.get_cmake_dir())')"
env -u PYTHONPATH nice -n 10 cmake --build . -j3
