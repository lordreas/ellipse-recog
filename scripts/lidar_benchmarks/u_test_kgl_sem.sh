#!/usr/bin/env bash
# KITTI global localisation of U on the SemanticKITTI poses (primary pose file; docs/unified_method.md correction):
# the same frozen variant, maps and evaluation on SemanticKITTI. Outputs under kitti_baselines/sem/.
cd "$(dirname "$0")"
export CORES=0-3 OMP_NUM_THREADS=4 KITTI_POSES=semantic
for m in ours_u ours_ua; do
  for s in 00 02 05 06 08; do
    for k in own control; do
      ./job.sh "uts_k1_${m}_${s}_${k}" shared ../kitti_baselines/run_kitti.py --method "$m" --seq "$s" --kind "$k" | tail -n 1
    done
  done
done
echo kgl_sem done
