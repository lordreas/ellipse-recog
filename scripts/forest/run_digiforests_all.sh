#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
DD=data/datasets/digiforests; L=data/work/demos/forest/logs
for p in c1 m2 m3 m4 m5; do
  [ -s $DD/zips/digiforests-ground-$p.zip ] || scripts/tools/mem_run.sh 1 curl -s -f -o $DD/zips/digiforests-ground-$p.zip https://www.ipb.uni-bonn.de/data/digiforest-dataset/data/digiforests-ground-$p.zip
  [ -d $DD/$p ] || unzip -q $DD/zips/digiforests-ground-$p.zip -d $DD/$p
done
scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/forest/digiforests_all.py m1 d2 c1 m2 m3 m4 m5 > $L/dfa.log 2>&1
env -u PYTHONPATH uv run python scripts/forest/d2_apply_frozen.py $(ls data/work/demos/forest/results/ | grep -E '^dfa_.*\.csv$' | grep -v frozen | sed 's/\.csv$//') > $L/dfa_frozen.log 2>&1
echo "done $(date '+%F %T')" > $L/dfa_done.txt
