#!/usr/bin/env bash
# All runs of docs/outram_protocol.md in one chain: single scan, map-only statistics, accumulation, timing passes.
# GPU jobs through gpu_lock.sh (shared; timing exclusive), memory below 8 GB, 3 threads.
set -uo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
R="env -u PYTHONPATH uv run python scripts/outram_protocol/run.py"
G() { scripts/tools/gpu_lock.sh "$1" scripts/tools/mem_run.sh 8 $R "${@:2}"; }
PAIRS="DCC01:DCC03 DCC02:DCC03 KAIST01:KAIST02 KAIST03:KAIST02"
$R prefetch
for p in $PAIRS; do G shared query --pair "$p" --method ours_uf; done
# truth check (processor only, 3 threads) beside the remaining GPU jobs
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/outram_protocol/truth.py > "${OUTRAM_LOGS:-/media/leonard/T9/ellipse-recog/outram_protocol/logs}/truth.log" 2>&1 &
TRUTH=$!
for m in DCC03 KAIST02; do G shared mapstat --map "$m" --mode final; G shared mapstat --map "$m" --mode final_accr; done
for p in $PAIRS; do G shared query --pair "$p" --method ours_ufa; done
for p in $PAIRS; do
  G exclusive query --pair "$p" --method ours_uf --sample 400 --tag _time --nocache
  G exclusive query --pair "$p" --method ours_ufa --sample 400 --tag _time --nocache
done
wait $TRUTH
echo CHAIN DONE
