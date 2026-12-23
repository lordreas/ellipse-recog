#!/usr/bin/env bash
# Second chain: map views with votes (experiment 8), then the experiment 2 check on maps rebuilt without the
# keyframes within 30 m of the query (hard.py reduced; needs analyze.py sel first). Shared-lock jobs of about 20
# queries each, so that exclusive jobs of others can pass. The city route (development area) is not in experiment 2.
set -u
cd "$(dirname "$0")"
T=../tools
run() { "$T/gpu_lock.sh" shared env -u PYTHONPATH OMP_NUM_THREADS=3 "$@"; }
for s in kgl mxs nclt sejong klc mlc rt_farm rt_short rt_l0806 rt_l1204 rt_l0718; do
  echo "== views $s $(date +%H:%M)"; run "$T/mem_run.sh" 8 uv run python hard.py views --set "$s" --n 1000 2>&1 | grep -v Warn
done
n=$(env -u PYTHONPATH uv run python -c "import json; print(len(json.load(open('/media/leonard/T9/ellipse-recog/calibration/hard/reduced_sel.json'))))")
for i in $(seq 0 20 "$n"); do
  echo "== reduced from $i $(date +%H:%M)"
  run env CAL_LIMIT=20 "$T/mem_run.sh" 8 uv run python hard.py reduced 2>&1 | grep -v Warn
done
echo "== done $(date +%H:%M)"
