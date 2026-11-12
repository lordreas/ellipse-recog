#!/usr/bin/env bash
# Run a command with a hard memory limit (RAM, no swap), so that a runaway job is killed alone and
# does not take the machine down. Usage: scripts/tools/mem_run.sh <GB> <command> [args...]
# Example: scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/vio/run_engine.py ...
# The limit is a cgroup of a transient user scope; it covers the command and all its children.
set -euo pipefail
gb="$1"; shift
exec systemd-run --user --scope --quiet --collect -p MemoryMax="${gb}G" -p MemorySwapMax=0 "$@"
