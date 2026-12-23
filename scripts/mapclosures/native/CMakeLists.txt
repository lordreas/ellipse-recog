# Benchmark binding of MapClosures (Gupta et al., IJRR 2026; github.com/PRBonn/MapClosures, tag v2.2.0 = PyPI
# map_closures 2.2.0). The authors' C++ library is built from their source tree with their own CMake (OpenCV 4.11,
# Sophus 1.24.6, srrg_hbst fetched as in their release); mc_bench.cpp adds only the calls this benchmark needs
# (describe a local map; a database that is queried without adding the query). docs/baseline_mapclosures.md.
cmake_minimum_required(VERSION 3.16...3.26)
project(mc_bench LANGUAGES CXX)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(MC_SRC "" CACHE PATH "MapClosures source tree (tag v2.2.0)")
set(USE_SYSTEM_OPENCV OFF CACHE BOOL "" FORCE)   # the OpenCV of the release wheel (4.11), not the system 4.6
set(PYBIND11_NEWPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
add_subdirectory(${MC_SRC}/cpp ${CMAKE_CURRENT_BINARY_DIR}/map_closures)
pybind11_add_module(mc_bench MODULE mc_bench.cpp)
target_link_libraries(mc_bench PUBLIC map_closures)
# the definitions of the authors' 3rdparty/hbst/hbst.cmake (directory scope there), for the tree used here
target_compile_definitions(mc_bench PRIVATE SRRG_HBST_HAS_EIGEN SRRG_HBST_HAS_OPENCV SRRG_MERGE_DESCRIPTORS)
