#!/usr/bin/env bash
# Run one query pack of the Commerge front part in N parallel parts (each under the 6 GB memory limit) and wait.
#   bash scripts/commerge/cm_run.sh <pack> <N> [extra args for cm_query.py]
set -uo pipefail
cd "$(dirname "$0")/../.."
pack=$1; n=$2; shift 2
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOGS=$WORK_ROOT/demos/commerge/logs
mkdir -p "$LOGS"
for k in $(seq 0 $((n - 1))); do
  scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run --no-sync python scripts/commerge/cm_query.py \
    --pack "$pack" --part "$k/$n" "$@" > "$LOGS/q_${pack}_${k}of${n}.log" 2>&1 &
done
wait
echo "pack $pack: all $n parts finished"
