#!/usr/bin/env bash
# Hard out-of-map check with a cut map (docs/proof/cut_map.md): per config build the map and its map-only files, run
# every query (single scan, accumulated) in shared GPU jobs under 30 minutes, delete the map folder; then the table.
# One process at a time. Log: <BIG>/logs/chain.log, end marker "END cut_map_chain".
set -u
cd "$(dirname "$0")/../.."
BIG=/media/leonard/T9/ellipse-recog/cut_map
LOG=$BIG/logs/chain.log
mkdir -p "$BIG/logs"
py() { scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/proof/cut_map.py "$@" 2>&1 | grep -v Warn | grep -v "landmark map:"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/proof/cut_map.py "$@" 2>&1 | grep -v Warn | grep -v "landmark map:"; }
{
  echo "START $(date '+%F %T')"
  for cfg in ${CFGS:-nclt_full nclt_c200 nclt_c500 glen_full glen_c200 glen_c500}; do
    echo "== $cfg build $(date '+%T')"; gpu build --cfg "$cfg"
    [ "${cfg%_full}" != "$cfg" ] && py mapcheck --cfg "$cfg"
    for mode in single acc; do
      for p in 0 1 2 3; do echo "== $cfg $mode $p $(date '+%T')"; gpu run --cfg "$cfg" --mode $mode --part $p --nparts 4; done
    done
    py clean --cfg "$cfg"
    echo "free T9 $(df -h --output=avail /media/leonard/T9 | tail -1)"
  done
  echo "== table $(date '+%T')"; py table > "$BIG/logs/table.txt"; echo "table exit $?"
  echo "END cut_map_chain $(date '+%F %T')"
} >> "$LOG" 2>&1
