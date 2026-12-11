#!/bin/bash
# Build okvis_app_export (CMake preset `minimal`, at most 6 jobs) from the OKVIS2-X source in external/okvis2-x of
# THIS checkout. In the agent worktree this folder holds a copy of the main checkout's submodule working tree with
# the loop-closure log option (scripts/lamaria/okvis_lc_log.patch); the main checkout's own build is not touched.
# Start through /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared and scripts/tools/mem_run.sh.
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$REPO/external/okvis2-x
cd "$SRC"
if ! grep -q "USE_CUDA:BOOL=OFF" build/minimal/CMakeCache.txt 2>/dev/null; then
  # the cache values of the main checkout's build: preset minimal with USE_CUDA=OFF (Ceres without CUDA)
  cmake --preset minimal -DUSE_CUDA=OFF > build_configure.log 2>&1 || { tail -30 build_configure.log; exit 1; }
fi
nice -n 10 cmake --build build/minimal --target okvis_app_export -j 6 > build_make.log 2>&1 || { tail -40 build_make.log; exit 1; }
ls -la build/minimal/okvis_app_export
if [ ! -f build/minimal/small_voc.yml.gz ]; then
  cp /home/leonard/git/ellipse-recog/external/okvis2-x/build/minimal/small_voc.yml.gz build/minimal/
fi
echo "build done"
