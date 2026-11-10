#!/usr/bin/env bash
# Build without installing host packages. Requires Docker and at least 12 GB free
# on Docker's data partition. Runtime libraries are copied to the workspace.
set -euo pipefail
cd "$(dirname "$0")/../.."
# BTC and STD are git submodules; this checks out the commits pinned by this
# repository (btc 742af157, std 6e5903cf).
git submodule update --init external/btc external/std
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
