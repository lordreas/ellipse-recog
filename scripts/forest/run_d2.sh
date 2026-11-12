#!/usr/bin/env bash
# D2 on DigiForests plot(s): generic objects (three parameter sets of the unchanged Boreas extractor) and the
# oracle stems from the labels; revisits inside one session; the shared engine with vote_dof = 'full'.
# Usage: scripts/forest/run_d2.sh <plot> <part> [variants]     (e.g. m1 tune)
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PLOT=${1:-m1}; PART=${2:-tune}
L=data/work/demos/forest/logs
slot() { while [ "$(pgrep -fc '^/home/leonard/git/ellipse-recog/\.venv/bin/python3 scripts/forest/')" -ge 2 ]; do sleep 10; done; }
D2="env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py"
VARIANTS=${3:-"default boreas trunks default_axis trunks_axis"}
for v in $VARIANTS; do slot; $D2 extract --plot $PLOT --variant $v > $L/d2_extract_${PLOT}_$v.log 2>&1; done
slot; $D2 eval --plot $PLOT --variant default --kind stems --part $PART --chance --debug 30 > $L/d2_eval_${PLOT}_stems.log 2>&1
for v in $VARIANTS; do slot; $D2 eval --plot $PLOT --variant $v --kind objects --part $PART --chance --debug 30 > $L/d2_eval_${PLOT}_$v.log 2>&1; done
grep -h '^{' $L/d2_eval_${PLOT}_*.log
