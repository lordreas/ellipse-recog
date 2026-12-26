#!/usr/bin/env bash
# Tilt test (docs/proof/tilt_test.md): three streams, at most three processes. Stream lm: landmark tilt (cached
# landmarks, no scan read). Streams nclt and mulran: scans from the NAS to the T9 cache, then scan tilt (single scan,
# then the accumulated subsample). Then the tables. Log: <OUT>/chain.log, end marker "END tilt_chain".
set -u
cd "$(dirname "$0")/../.."
OUT=/media/leonard/T9/ellipse-recog/tilt_test
LOG=$OUT/chain.log
cpu() { scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/proof/tilt_test.py "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/proof/tilt_test.py "$@"; }
scan_stream() {
  local s=$1
  cpu cache --set "$s"
  for p in 0 1; do gpu run --set "$s" --row single --form scan --kind own --part $p --nparts 2; done
  gpu run --set "$s" --row single --form scan --kind ctl
  for p in 0 1 2 3; do gpu run --set "$s" --row acc --form scan --kind own --part $p --nparts 4; done
  gpu run --set "$s" --row acc --form scan --kind ctl
  echo "stream $s end $(date '+%F %T')"
}
{
  echo "START $(date '+%F %T')"
  ( for s in nclt mulran; do for row in single acc; do
      gpu run --set $s --row $row --form lm --kind own
      gpu run --set $s --row $row --form lm --kind ctl
    done; done; echo "stream lm end $(date '+%F %T')" ) > "$OUT/chain_lm.log" 2>&1 &
  scan_stream nclt > "$OUT/chain_nclt.log" 2>&1 &
  scan_stream mulran > "$OUT/chain_mulran.log" 2>&1 &
  wait
  tail -n 2 "$OUT/chain_lm.log" "$OUT/chain_nclt.log" "$OUT/chain_mulran.log"
  env -u PYTHONPATH uv run python scripts/proof/tilt_test.py table > "$OUT/table.txt" 2>&1
  echo "table exit $?"
  echo "END tilt_chain $(date '+%F %T')"
} >> "$LOG" 2>&1
