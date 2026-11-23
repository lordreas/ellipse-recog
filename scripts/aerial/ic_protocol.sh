#!/usr/bin/env bash
# Image check, the fixed protocol (docs/sat_imgcheck.md section 12) for one hypothesis list and its control by omission:
#   bash scripts/aerial/ic_protocol.sh <id> [<id> ...]      (id of results/pc-hyp1000-pc-<id>.npz, ends in -s0 or -s3;
#                                                            the control is pc-hyp1000-pc-<id>-nim.npz)
# 1. GPU scores of the first 300 hypotheses (the list, a pause, the control);
# 2. the frozen gradient rule: mean z, thresholds 5.057 (single) / 4.813 (strips) at N = 100 and N = 300;
# 3. the frozen RoMa stage n3 > 16 on every acceptance and on the look-alike of every control query (run key in the
#    pair names);
# 4. the table (a) N = 100, (b) N = 300, (c) N = 100 + RoMa, (d) N = 300 + RoMa: imgcheck/protocol_<id>.md.
# Nothing in it depends on the results: no threshold, N or score is chosen here.
set -euo pipefail
cd "$(dirname "$0")/../.."
for id in "$@"; do
  bash scripts/aerial/ic_runs_gpu.sh gpu05 300 "hyp1000-pc-$id"
  timeout 60 tail -f /dev/null || true                     # a pause for the other GPU jobs
  bash scripts/aerial/ic_runs_gpu.sh gpu05 300 "hyp1000-pc-$id-nim"
  TAG=gpu05 NS="100 300" MODES="all100" bash scripts/aerial/ic_transfer.sh "h1000-$id" "h1000-$id-nim"
  TAG=gpu05 NS="100 300" bash scripts/aerial/ic_roma_h1000.sh "$id"
  env -u PYTHONPATH uv run python scripts/aerial/ic_protocol.py "$id"
done
