#!/usr/bin/env bash
# GPU pass 3 of the freeway opposite-direction study (docs/lidar_fw_opposite.md): the guard sets (same direction,
# Glen Shields E) for a list variant (no reference, no object counts). One shared GPU lock per call.
#   bash scripts/limits/fo_pass3.sh <tag> '<JSON of method values>'
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1"; tweak="$2"
run() { env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag "$tag" --tweak "$tweak" --no-ref --no-objcount "$@"; }
run --set same
run --set gse
