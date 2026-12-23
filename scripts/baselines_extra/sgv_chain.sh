#!/usr/bin/env bash
# EgoNN + SpectralGV: features of the query sets without a stored EgoNN table, then every EgoNN run answered again
# (docs/baselines_extra.md section 1). One job at a time; GPU jobs under the shared lock; 8 GB per job.
set -uo pipefail
main=/home/leonard/git/ellipse-recog
cd "$main"
PY=$main/data/work/demos/spires_baselines/env/me_gpu/bin/python
LOG=/media/leonard/T9/ellipse-recog/baselines_extra/logs
mkdir -p "$LOG"
job() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 "$@"; }
log() { echo "$(date '+%F %T') $*" >> "$LOG/sgv_chain.log"; }
X=scripts/baselines_extra/egonn_sgv.py
if [ "${SKIP_FEATS:-0}" != 1 ]; then
  for s in DCC02 Sejong02; do
    job "$PY" $X feats --data mulran --seq $s >> "$LOG/sgv_feats.log" 2>&1; log "feats mulran $s exit $?"
  done
  for s in 2012-05-26 2012-08-20 2012-02-04 2012-03-17 2012-06-15 2012-09-28 2012-11-16 2013-02-23; do
    job "$PY" $X feats --data nclt --seq $s >> "$LOG/sgv_feats.log" 2>&1; log "feats nclt $s exit $?"
  done
fi
job "$PY" $X run --family klc >> "$LOG/sgv_run.log" 2>&1; log "run klc exit $?"
job "$PY" $X run --family mlc >> "$LOG/sgv_run.log" 2>&1; log "run mlc exit $?"
job "$PY" $X run --family kgl --kitti-dir sem >> "$LOG/sgv_run.log" 2>&1; log "run kgl sem exit $?"
job env KITTI_POSES=kitti "$PY" $X run --family kgl --kitti-dir base >> "$LOG/sgv_run.log" 2>&1; log "run kgl base exit $?"
job "$PY" $X run --family xs >> "$LOG/sgv_run.log" 2>&1; log "run xs exit $?"
log "chain done"
