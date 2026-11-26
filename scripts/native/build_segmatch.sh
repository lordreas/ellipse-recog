#!/usr/bin/env bash
# Build the native part of the SegMatch baseline (scripts/native/segmatch_native.cpp) against the system PCL 1.14
# and OpenCV 4.6 (no ROS, no container). Output: external/native_runtime/libsegmatch_native.so (git-ignored).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/external/native_runtime"
mkdir -p "$out"
g++ -O3 -std=c++17 -shared -fPIC -o "$out/libsegmatch_native.so" "$here/segmatch_native.cpp" \
  -I/usr/include/pcl-1.14 -I/usr/include/eigen3 -I/usr/include/opencv4 \
  -lpcl_common -lpcl_search -lpcl_kdtree -lpcl_sample_consensus -lpcl_registration -lpcl_recognition \
  -lopencv_core -lopencv_ml
echo "built $out/libsegmatch_native.so"
