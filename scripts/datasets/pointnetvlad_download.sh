#!/usr/bin/env bash
# Download the PointNetVLAD benchmark submaps (Oxford RobotCar + in-house U.S., R.A., B.D.), benchmark_datasets.zip, 5.39 GB.
# Source: Google Drive link in the README of https://github.com/mikacuy/pointnetvlad ("Dataset set-up"). Resumable (curl -C -).
# Usage: pointnetvlad_download.sh <target_dir>
set -euo pipefail
target=${1:?target dir}
mkdir -p "$target"
curl -s -L -C - -A "dataset-client/1.0" -o "$target/benchmark_datasets.zip" \
  "https://drive.usercontent.google.com/download?id=1rflmyfZ1v9cGGH0RL4qXRrKhg-8A-U9q&export=download&confirm=t"
stat -c '%s %n' "$target/benchmark_datasets.zip"
