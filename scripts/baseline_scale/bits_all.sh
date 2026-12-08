#!/usr/bin/env bash
# bits.py on the processor only (nice 19, 3 threads, 3 cores, 10 GB, no GPU): BEVPlace++ for the three query sets.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
cd "$here"
for q in "${@:-kitti00 dcc02 nclt0204}"; do
  for qq in $q; do
    nice -n 19 "$main/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
      MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= taskset -c 0-2 "$main/.venv/bin/python" bits.py run --qset "$qq" \
      --method bevplace 2>&1 | tail -n 1
  done
done
