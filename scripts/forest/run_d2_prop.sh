#!/usr/bin/env bash
# D2 post-hoc variant (decided after the frozen D2 report run): acceptance line proportional to N, calibrated on
# the tune part M1 only (zero wrong answers on M1 at count >= 0.70 N), applied to plot D2 across sessions.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=data/work/demos/forest/logs
slot() { while [ "$(pgrep -fc '^/home/leonard/git/ellipse-recog/\.venv/bin/python3 scripts/forest/')" -ge 2 ]; do sleep 10; done; }
D2="env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py"
slot; $D2 eval --plot d2 --variant trunks --kind objects --part report --map-session 2023-03_exp20-d2 \
  --engine-json '{"accept_count": 0.0, "accept_slope": 0.70}' --name d2_d2x_trunks_prop > $L/d2_eval_d2x_trunks_prop.log 2>&1
