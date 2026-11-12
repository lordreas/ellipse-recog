#!/usr/bin/env bash
# All Wild-Places / WildScenes sequences with the generic extractor and the frozen DigiForests settings, one process at a time.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
L=data/work/demos/forest/logs; W="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/forest/wildscenes.py"
for f in venman karawatha; do
  $W extract --forest $f > $L/ws_extract_$f.log 2>&1
  $W level2 --forest $f > $L/ws_level2_$f.log 2>&1
done
for m in V-01 V-02 V-03; do $W eval --forest venman --map-session $m --qstride 2 > $L/ws_venman_m$m.log 2>&1; done
for m in K-01 K-03; do $W eval --forest karawatha --map-session $m --qstride 2 > $L/ws_karawatha_m$m.log 2>&1; done
echo "done $(date '+%F %T')" > $L/ws_done.txt
