#!/usr/bin/env bash
# The Commerge front part on a C3 pair in N parallel parts (KISS-Matcher about 4 threads each) and wait.
#   bash scripts/commerge/cm_c3front.sh <map session> <query session> <N> [--every k]
set -uo pipefail
cd "$(dirname "$0")/../.."
m=$1; q=$2; n=$3; shift 3
LOGS=/home/leonard/git/ellipse-recog/data/work/demos/commerge/logs
# write the memory-mapped point files once, before the parts start
env -u PYTHONPATH uv run --no-sync python -c "
import sys; sys.path.insert(0, 'scripts/commerge'); import mcd_run as R; R.KF('$m'); R.KF('$q')"
for k in $(seq 0 $((n - 1))); do
  scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run --no-sync python scripts/commerge/mcd_run.py front \
    --map "$m" --query "$q" --part "$k/$n" "$@" > "$LOGS/front_${m}_${q}_$k.log" 2>&1 &
done
wait
echo "front $m -> $q: all $n parts finished"
