#!/usr/bin/env bash
# Python of the key ablation (final design): the source of this checkout, the data of the main checkout, the caches in
# the ablation's own folder (KA_BIG); the stored tables of docs/key_ablation.md are read, never written (KA_RO).
WT="$(cd "$(dirname "$0")/../.." && pwd)"
MAIN=/home/leonard/git/ellipse-recog
exec env -u PYTHONPATH PYTHONPATH="$WT/src" WORK_ROOT="$MAIN/data/work" MAIN_CHECKOUT="$MAIN" \
  KA_BIG=/media/leonard/T9/ellipse-recog/key_ablation_final KA_RO=/media/leonard/T9/ellipse-recog/key_ablation \
  KA_SMALL=/media/leonard/T9/ellipse-recog/key_ablation_final/small OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
  "$MAIN/.venv/bin/python" "$@"
