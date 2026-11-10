#!/usr/bin/env bash
# Build without installing host packages. Requires Docker and at least 12 GB free
# on Docker's data partition. Runtime libraries are copied to the workspace.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p external
if [ ! -d external/btc ]; then
  git clone https://github.com/hku-mars/btc_descriptor external/btc
  git -C external/btc checkout 742af157036144edad9a8350330c0158ea1a40d5
fi
if [ ! -d external/std ]; then
  git clone https://github.com/hku-mars/STD external/std
  git -C external/std checkout 6e5903cfa2aaed5ca3c9e7d21424eebcca7655bb
fi
uv run python scripts/native/prepare_sources.py
docker build -t ellipse-forest-baselines scripts/native
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" ellipse-forest-baselines sh -ec '
  cmake -S scripts/native -B external/standalone/build
  cmake --build external/standalone/build -j2
  mkdir -p external/native_runtime
  ldd external/standalone/build/btc_forest external/standalone/build/std_forest |
    awk "/=> \\/|^\\s*\\// {for(i=1;i<=NF;i++) if (\$i ~ /^\\//) print \$i}" |
    sort -u > external/native_runtime/libraries.txt
  xargs -a external/native_runtime/libraries.txt cp -L --parents -t external/native_runtime
  cp -L --parents /lib64/ld-linux-x86-64.so.2 external/native_runtime/
'
