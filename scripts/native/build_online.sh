#!/usr/bin/env bash
# Build the STD / BTC runners with the online mode (runner.cpp) into a separate folder, so the runners of the main
# checkout (external/standalone/build) stay as they are. Same Docker image and steps as build.sh; the prepared
# sources of the main checkout (external/standalone/{btc,std}) are mounted read-only.
#   scripts/native/build_online.sh <output folder>
# Output: <out>/build/{btc,std}_forest and <out>/runtime (the runtime libraries of the image, as build.sh).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
out="$1"
mkdir -p "$out"
docker build -t ellipse-forest-baselines "$here"
docker run --rm --user "$(id -u):$(id -g)" -v "$here:/work/scripts/native:ro" \
  -v "$main/external/standalone:/work/external/standalone:ro" -v "$out:/out" ellipse-forest-baselines sh -ec '
  cmake -S /work/scripts/native -B /out/build
  cmake --build /out/build -j2
  mkdir -p /out/runtime
  ldd /out/build/btc_forest /out/build/std_forest |
    awk "/=> \\/|^\\s*\\// {for(i=1;i<=NF;i++) if (\$i ~ /^\\// && \$i !~ /:\$/) print \$i}" |
    sort -u > /out/runtime/libraries.txt
  xargs -a /out/runtime/libraries.txt cp -L --parents -t /out/runtime
  cp -L --parents /lib64/ld-linux-x86-64.so.2 /out/runtime/
'
ls -la "$out/build"/*_forest
