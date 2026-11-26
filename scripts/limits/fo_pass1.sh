#!/usr/bin/env bash
# GPU pass 1 of the freeway opposite-direction study (docs/lidar_fw_opposite.md): the tuning part, its not-in-map
# control, and the two guard sets, with the reference and the 512-bin lists (fo_run.py). One shared GPU lock.
#   bash scripts/limits/fo_pass1.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="${1:-l512}"
run() { env -u PYTHONPATH uv run python scripts/limits/fo_run.py --tag "$tag" "$@"; }
run --set tune
run --set tune --control
run --set same
run --set gse
