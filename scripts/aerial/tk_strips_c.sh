#!/usr/bin/env bash
# (c) of the strip runs at 2,460 km2 (tune only): triples with 12 query neighbours and a cap of 8,192 query triples
# (a strip forms 4,952 median, 6,146 at most: the cap cuts nothing), 2 m, the bound key of the agent "key"
# (configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml); NPROC processes on disjoint pieces; EVERY=2 for every 2nd query.
# Then the lists, the rank merge with the pairs (b) and the image checks.   NPROC=4 EVERY=1 bash scripts/aerial/tk_strips_c.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
L=$WORK_ROOT/demos/aerial/tk_logs
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
P=pc-hyp1000-
NPROC=${NPROC:-4}; EVERY=${EVERY:-1}
TC=tk_h24800_p5o200_s3q8k_t12_kbL_b512
RC=tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL
RB=tk-tune-B24.8km-P5o200-k2-rel01-key-s7
CARGS="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --strips 3 --config configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml
  --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19 --piece-dirs"
[ "$EVERY" != 1 ] && CARGS="$CARGS --every $EVERY"
pids=()
for i in $(seq 0 $((NPROC - 1))); do
  pl=$(seq -s, $i $NPROC 99)
  ( GPU_GB=3.5 bash scripts/aerial/tk_pcjob.sh "$TC" $CARGS --pieces "$pl" ) &
  pids+=($!)
  sleep 20
done
for p in "${pids[@]}"; do tail --pid="$p" -f /dev/null; done
GPU_GB=3.5 bash scripts/aerial/tk_pcjob.sh "$TC" $CARGS            # pieces of a stopped process
STRIP=3 bash scripts/aerial/tk_eval.sh "$TC" "$RC" >> "$L/eval_$TC.log" 2>&1
echo "$(date +%T) strips (c) evaluated" >> "$L/batch.log"
MR=tk-tune-B24.8km-P5o200-s7-mergedrrk2t12
for s in "" "-nim"; do
  $M scripts/aerial/tk_merge_lists.py ${P}$RB-g512-s3$s-ordnfa.npz ${P}$RC-g512-s3$s-ordnfa.npz \
    ${P}$MR-g512-s3$s-ordnfa.npz --mode rank >> "$L/strips_merge.log" 2>&1
done
bash scripts/aerial/tk_ic2.sh tk2460s-t12-g512-s3-ordnfa ${P}$RC-g512-s3-ordnfa.npz ${P}$RC-g512-s3-nim-ordnfa.npz \
  $RC-g512-s3.json $RC-g512-s3-nim.json > "$L/ic_tk2460s-t12.log" 2>&1 &
bash scripts/aerial/tk_ic2.sh tk2460s-mrrk2t12-g512-s3-ordnfa ${P}$MR-g512-s3-ordnfa.npz ${P}$MR-g512-s3-nim-ordnfa.npz \
  $RB-g512-s3.json $RB-g512-s3-nim.json > "$L/ic_tk2460s-mrrk2t12.log" 2>&1
wait
echo "$(date +%T) image checks done strips (c), (b)+(c)" >> "$L/batch.log"
