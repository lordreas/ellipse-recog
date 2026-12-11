#!/usr/bin/env bash
# Check 2 of a world with heights on the first map where the quota table drops triples: the stock path (map_tuples of
# the whole landmark set, select_map_tuples, full engine cache, table built by the method at its first load, no runtime
# options) against the streamed build. The stock enumeration holds about 6 KB per landmark (methods/ours.wide_pool):
# above 10 GB it runs through big.sh (exclusive lock).
#   SYNTH_WORLD=h1 scripts/synth_saturation/check2q.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1
MEM=/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh
GPU="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared"
PY="env -u PYTHONPATH uv run python"
S=scripts/synth_saturation
read -r R host < <($MEM 2 $PY -c "
import json, sys
sys.path.insert(0, '$S')
import common as C
for R in (9, 13, 19, 28, 42, 61, 90, 132, 194, 285, 418, 613):
    b = json.loads((C.map_dir(R).parent / 'build.json').read_text())
    if b['table_entries'] < b['selected']:
        print(R, max(10, int(6e3 * b['landmarks'] / 2 ** 30 + 3)))
        break
")
echo "check 2 with the quota acting ($SYNTH_WORLD): R $R, host $host GB"
if [ "$host" -le 10 ]; then
  $MEM 10 $PY $S/build.py stock --R "$R"
else
  $S/big.sh "$host" 1 $PY $S/build.py stock --R "$R"
fi
$GPU $MEM 10 $PY $S/run.py map --R "$R" --sigmas 0,0.1,0.3 --control --tag check
$GPU $MEM 10 $PY $S/run.py map --R "$R" --kind stock --no-opts --sigmas 0,0.1,0.3 --control --tag check
$MEM 10 $PY $S/checks.py identity --R "$R" --tag check
