#!/usr/bin/env bash
# Build the C++ library of KISS-Matcher (MIT-SPARK/KISS-Matcher, MIT licence; tag v1.0.2 = the PyPI 1.0.2 release,
# fetched with fetch_code.sh into third_party/KISS-Matcher) and our map server (kiss_server.cpp: map features
# computed once, one query per stdin line). No sudo.
#   scripts/spires_baselines/env_kiss_cpp.sh
# Dependencies from the system (Ubuntu 24.04 packages): Eigen 3.4.0 (libeigen3-dev), oneTBB 2021.11 (libtbb-dev),
# FLANN 1.9.2 (libflann-dev), LZ4 (liblz4-dev), OpenMP (GCC). CMake fetches ROBIN v.1.2.7 (MIT-SPARK/ROBIN tarball,
# as the library's own robin.cmake) and, through ROBIN, PMC (parallel maximum clique). The wheel bundles TBB 2022 and
# FLANN 1.9.1 instead; the code of the library is the same.
# Output: <W>/third_party/kiss_cpp/build/kiss_server. Memory limit 10 GB, at most 4 compile jobs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
tp="$main/data/work/demos/spires_baselines/third_party"
src="$tp/KISS-Matcher"
[ -d "$src/cpp/kiss_matcher" ] || "$here/fetch_code.sh" MIT-SPARK/KISS-Matcher v1.0.2
proj="$tp/kiss_cpp"
mkdir -p "$proj"
cp "$here/kiss_server.cpp" "$proj/kiss_server.cpp"
cat > "$proj/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(kiss_server LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory($src/cpp/kiss_matcher \${CMAKE_BINARY_DIR}/kiss_matcher)
add_executable(kiss_server kiss_server.cpp)
target_link_libraries(kiss_server PRIVATE kiss_matcher_core)
target_compile_options(kiss_server PRIVATE -O3)
EOF
cmd=(bash -c "cmake -S '$proj' -B '$proj/build' -DCMAKE_BUILD_TYPE=Release -DUSE_CCACHE=OFF \
  -DUSE_SYSTEM_EIGEN3=ON -DUSE_SYSTEM_TBB=ON -DUSE_SYSTEM_ROBIN=OFF \
  && cmake --build '$proj/build' --target kiss_server -j 4")
"$main/scripts/tools/mem_run.sh" 10 "${cmd[@]}"
ls -l "$proj/build/kiss_server"
