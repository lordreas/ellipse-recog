#!/usr/bin/env bash
# Split counts on the loop-closure development drives (docs/fp_audit.md): block maps rebuilt one after the other.
set -u
cd "$(dirname "$0")/../.."
run() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/fp_audit/objcount.py "$@"; }
for s in 07 09 13 15 16 18 03 04 10; do run lcdev "$s" --data kitti; done
run lcdev Riverside03 --data mulran
