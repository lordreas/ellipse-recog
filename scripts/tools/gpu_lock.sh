#!/usr/bin/env bash
# One GPU, several agents. Take this lock for every GPU job.
#   scripts/tools/gpu_lock.sh shared    <command> [args...]   jobs below 4 GB of GPU memory, no timing
#   scripts/tools/gpu_lock.sh exclusive <command> [args...]   freeway-size jobs (more than 4 GB) and every
#                                                              run whose times or memory are reported
# An exclusive job waits until all running shared jobs have ended, and shared jobs wait for it. Exclusive
# requests have priority: a waiting exclusive job holds a gate that every new shared job must pass first, so
# a steady stream of shared jobs cannot starve it (plain flock has no such rule). Keep shared jobs short
# (under 30 minutes; split long runs) so that an exclusive job can start.
set -euo pipefail
mode="$1"; shift
root="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$root/data/work/locks"
lock="$root/data/work/locks/gpu.lock"
gate="$root/data/work/locks/gpu.gate"
case "$mode" in
  shared)
    flock -s "$gate" true                  # blocks while an exclusive job waits or runs
    exec flock -s "$lock" "$@" ;;
  exclusive)
    exec 9>"$gate"
    flock -x 9                             # from now on new shared jobs wait; held until the command ends
    exec flock -x "$lock" "$@" ;;
  *) echo "usage: gpu_lock.sh shared|exclusive <command>" >&2; exit 2 ;;
esac
