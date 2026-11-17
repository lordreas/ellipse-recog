#!/usr/bin/env bash
# One GPU, several agents. Take this lock for every GPU job.
#   scripts/tools/gpu_lock.sh shared    <command> [args...]   jobs below 4 GB of GPU memory, no timing
#   scripts/tools/gpu_lock.sh exclusive <command> [args...]   freeway-size jobs (more than 4 GB) and every
#                                                              run whose times or memory are reported
# An exclusive job waits until all shared jobs have ended, and shared jobs wait for it. Keep shared jobs
# short (under 30 minutes) so that an exclusive job can start.
set -euo pipefail
mode="$1"; shift
root="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$root/data/work/locks"
case "$mode" in
  shared) flag=-s ;;
  exclusive) flag=-x ;;
  *) echo "usage: gpu_lock.sh shared|exclusive <command>" >&2; exit 2 ;;
esac
exec flock "$flag" "$root/data/work/locks/gpu.lock" "$@"
