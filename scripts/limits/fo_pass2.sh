#!/usr/bin/env bash
# GPU pass 2 of the freeway opposite-direction study (docs/lidar_fw_opposite.md, F2d): list variants on the tuning part
# and its control (no reference, no object counts). One shared GPU lock per call.
#   bash scripts/limits/fo_pass2.sh <tag> '<JSON of method values>'
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1"; tweak="$2"
run() { env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag "$tag" --tweak "$tweak" --no-ref --no-objcount "$@"; }
run --set tune
run --set tune --control
