#!/usr/bin/env bash
# D2 report part: plot D2, frozen values of configs/forest/d2.toml [frozen]; (1) across sessions: map = session
# 2023-03, queries = sessions 2023-10 and 2024-07 (the sessions share one frame, scripts/forest/sessions_frame_check.py);
# (2) revisits inside each session. Also the unchanged extractor (default, Boreas line) and the oracle stems (diagnosis).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=data/work/demos/forest/logs
slot() { while [ "$(pgrep -fc '^/home/leonard/git/ellipse-recog/\.venv/bin/python3 scripts/forest/')" -ge 2 ]; do sleep 10; done; }
D2="env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py"
for v in trunks default; do slot; $D2 extract --plot d2 --variant $v > $L/d2_extract_d2_$v.log 2>&1; done
X="--map-session 2023-03_exp20-d2"
slot; $D2 eval --plot d2 --variant trunks --kind objects --part report --chance --debug 30 $X \
  --engine-json '{"accept_count": 21.5, "accept_slope": 0.16}' --name d2_d2x_trunks_frozen > $L/d2_eval_d2x_trunks.log 2>&1
slot; $D2 eval --plot d2 --variant default --kind objects --part report --chance --debug 30 $X --name d2_d2x_default_objects > $L/d2_eval_d2x_default.log 2>&1
slot; $D2 eval --plot d2 --variant default --kind stems --part report --chance --debug 30 $X --name d2_d2x_default_stems > $L/d2_eval_d2x_stems.log 2>&1
slot; $D2 eval --plot d2 --variant trunks --kind objects --part report --chance --debug 30 \
  --engine-json '{"accept_count": 21.5, "accept_slope": 0.16}' --name d2_d2_trunks_frozen > $L/d2_eval_d2_trunks.log 2>&1
slot; $D2 eval --plot d2 --variant default --kind objects --part report --chance --debug 30 > $L/d2_eval_d2_default.log 2>&1
slot; $D2 eval --plot d2 --variant default --kind stems --part report --chance --debug 30 > $L/d2_eval_d2_stems.log 2>&1
env -u PYTHONPATH uv run python scripts/forest/summary_d2.py
