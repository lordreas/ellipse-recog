#!/usr/bin/env bash
# Shape triples on the 2,500 km2 distractor map with lookup_chunk = 16 (the default run ran out of memory: the
# 2-number descriptor returns about 130 million candidates per lookup chunk of 512 probes). First a check that the
# smaller chunk gives the same answers (25 km2, tune), then one run per part.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
C=configs/aerial/sat_final/sat_tri2d_known_s3_chunk16.toml
run() { $LOCK shared scripts/tools/mem_run.sh 14 $PY scripts/aerial/run.py --every 1 --debug 20 --variant seg_roof30 \
        --map sat_seg_roof30 --half 650 --config $C --strip 3 "$@" > /dev/null 2>&1 || echo "FAILED $*"; }
run --part tune --run-id aerial-tune-D25c16-tri2d_known-s3 --distractors 25
run --part tune --run-id aerial-tune-D2500-tri2d_known-s3 --distractors 2500
run --part report --run-id aerial-report-D2500-tri2d_known-s3 --distractors 2500
