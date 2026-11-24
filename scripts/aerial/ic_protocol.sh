#!/usr/bin/env bash
# Image check, the fixed protocol (docs/sat_imgcheck.md section 12) for one hypothesis list and its control by omission:
#   bash scripts/aerial/ic_protocol.sh <id> [<control id>]
#   (list results/pc-hyp1000-pc-<id>.npz, id contains -s0 or -s3; control results/pc-hyp1000-pc-<control id>.npz,
#    default <id>-nim)
# 1. GPU scores of the first NMAX hypotheses (default 300; the list, a pause, the control);
# 2. the frozen gradient rule: mean z, thresholds 5.057 (single) / 4.813 (strips) at each N of NS (default "100 300");
# 3. the frozen RoMa stage n3 > 16 on every acceptance and on the look-alike of every control query (run key in the
#    pair names);
# 4. the table for each N, gradient rule and with the RoMa stage: imgcheck/protocol_<id>.md.
# Nothing in it depends on the results: no threshold, N or score is chosen here.
set -euo pipefail
cd "$(dirname "$0")/../.."
id="$1"; ctl="${2:-$id-nim}"
NMAX=${NMAX:-300}; NS=${NS:-100 300}
bash scripts/aerial/ic_runs_gpu.sh gpu05 "$NMAX" "hyp1000-pc-$id"
timeout 60 tail -f /dev/null || true                     # a pause for the other GPU jobs
bash scripts/aerial/ic_runs_gpu.sh gpu05 "$NMAX" "hyp1000-pc-$ctl"
TAG=gpu05 NS="$NS" MODES="all100" bash scripts/aerial/ic_transfer.sh "h1000-$id" "h1000-$ctl"
CTRL="$ctl" TAG=gpu05 NS="$NS" bash scripts/aerial/ic_roma_h1000.sh "$id"
IC_NS="$NS" env -u PYTHONPATH uv run python scripts/aerial/ic_protocol.py "$id" "$ctl"
