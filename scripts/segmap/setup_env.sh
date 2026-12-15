#!/usr/bin/env bash
# SegMap (Dube et al., RSS 2018 / IJRR 2020; github.com/ethz-asl/segmap) as a baseline (docs/baseline_segmap.md
# section 1). Everything goes under data/work/envs/segmap of the main checkout:
#   code/src/          the authors' code at commit 7b9b258 (read only, reference of the port)
#   code/laser_slam/   ethz-asl/laser_slam at 4aabe54 (input filters and the local-map queue; read only)
#   venv/              Python 3.12, tensorflow-cpu 2.18.0 (tf.compat.v1 runs the TF 1 checkpoint), numpy, scipy,
#                      pandas, pyarrow; separate from the repository environment
#   native/            libsegmatch_native.so: scripts/native/segmatch_native.cpp (pcl::GeometricConsistencyGrouping
#                      of the system PCL 1.14) built with g++
#   weights/segmap/    the released checkpoint (segmap64): unzipped from the user's segmap.zip (not fetched here)
#   scripts/tools/mem_run.sh 10 scripts/segmap/setup_env.sh [path of segmap.zip]
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
E="$main/data/work/envs/segmap"
mkdir -p "$E/code" "$E/native" "$E/weights"
[ -d "$E/code/src" ] || git clone -q https://github.com/ethz-asl/segmap.git "$E/code/src"
git -C "$E/code/src" checkout -q 7b9b2581cdf2de92e29df8c8ea7fcb6909acf617
[ -d "$E/code/laser_slam" ] || git clone -q https://github.com/ethz-asl/laser_slam.git "$E/code/laser_slam"
git -C "$E/code/laser_slam" checkout -q 4aabe54b7b1a6aeda5592ac78734ded59f5c50ce
if [ ! -x "$E/venv/bin/python" ]; then
  uv venv -q -p 3.12 "$E/venv"
  VIRTUAL_ENV="$E/venv" uv pip install -q tensorflow-cpu==2.18.0 numpy scipy pandas pyarrow
fi
g++ -O3 -std=c++17 -shared -fPIC -o "$E/native/libsegmatch_native.so" "$main/scripts/native/segmatch_native.cpp" \
  -I/usr/include/pcl-1.14 -I/usr/include/eigen3 -I/usr/include/opencv4 \
  -lpcl_common -lpcl_search -lpcl_kdtree -lpcl_sample_consensus -lpcl_registration -lpcl_recognition \
  -lopencv_core -lopencv_ml
if [ $# -ge 1 ] && [ ! -f "$E/weights/segmap/model.ckpt.meta" ]; then unzip -q -o "$1" -d "$E/weights"; fi
md5sum "$E/weights/segmap/"*
# expected: graph.pb 5e6af4fe9c8d2d23d6163d009a125dfc, model.ckpt.data-00000-of-00001 b19f83546da843f7de1227cc17edbd0e,
# model.ckpt.index f7c124b0fb988fcd17607c8e5c172239, model.ckpt.meta 9b60e64dfc2b91cd3e839a3a6e81fdb0
# (segmap.zip 2e62c3f6a61584d095de3bef24e24eab)
