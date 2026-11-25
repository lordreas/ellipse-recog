#!/usr/bin/env bash
# The full test suite through the GPU lock and the memory limit (brief "tuples"); log tk_logs/pytest.log, then the
# counts of passed (.) and skipped (s) tests and the exit code.
set -uo pipefail
cd "$(dirname "$0")/../.."
L=/home/leonard/git/ellipse-recog/data/work/demos/aerial/tk_logs/pytest.log
/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH \
  OMP_NUM_THREADS=2 nice -n 10 uv run pytest -p no:warnings -rs -q > "$L" 2>&1
code=$?
grep -E '^[.sFE]+ +\[' "$L" | cut -d' ' -f1 | tr -d '\n' | fold -w1 | sort | uniq -c
grep -E "FAILED|ERROR" "$L" | head -5
echo "exit code $code"
