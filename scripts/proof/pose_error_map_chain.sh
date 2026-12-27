#!/usr/bin/env bash
# Maps from keyframe poses with errors (docs/proof/pose_error_map.md). Model none first (the equality check), then
# three streams over the other models; per model the four maps (build, map-only steps, queries), then the map folders
# are deleted. Every GPU job under the shared lock and an 8 GB memory limit. Then the tables.
# Log: <BIG>/logs/chain.log, end marker "END pose_error_map_chain".
set -u
cd "$(dirname "$0")/../.."
BIG=/media/leonard/T9/ellipse-recog/pose_error_map
LOG=$BIG/logs/chain.log
mkdir -p "$BIG/logs"
py() { env -u PYTHONPATH uv run python scripts/proof/pose_error_map.py "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/pose_error_map.py "$@"; }
KEYS="lm_test2 control_kitti00_lm_test2 ours_u_Riverside01 ours_u_DCC01"
model() {
  local m=$1
  for k in $KEYS; do gpu do --cfg "$m" --key "$k" || echo "FAILED $m $k"; done
  py clean --cfg "$m"
  echo "model $m end $(date '+%F %T')"
}
stream() { for m in "$@"; do model "$m"; done; }
{
  echo "START $(date '+%F %T')"
  [ -f "$BIG/models.json" ] || scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/proof/pose_error_map.py poses
  model none
  stream pitch1 pitch4 roll2 mirror_c3 drift10 zdrift05 > "$BIG/logs/s1.log" 2>&1 &
  stream pitch2 roll1 mirror drift05 drift10_lc noise_t01 > "$BIG/logs/s2.log" 2>&1 &
  stream drift05_lc zdrift10 noise_t03 noise_r05 noise_r10 > "$BIG/logs/s3.log" 2>&1 &
  wait
  tail -n 3 "$BIG/logs/s1.log" "$BIG/logs/s2.log" "$BIG/logs/s3.log"
  scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/pose_error_map.py table > "$BIG/logs/table.txt" 2>&1
  echo "table exit $?"
  echo "END pose_error_map_chain $(date '+%F %T')"
} >> "$LOG" 2>&1
