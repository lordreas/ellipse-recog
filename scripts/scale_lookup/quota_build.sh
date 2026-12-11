#!/usr/bin/env bash
# Builds of the quota ablation (docs/scale_lookup.md section 15), processor only, one job after the other: the k13 joint
# maps at 300 and 1,000 km, the quota tables of 128 and 512 of the joint maps, and the check that a table built from the
# blocks equals the stored one (n0526 300 km, quota 256). 10 GB memory limit, 3 threads, nice 10.
#   scripts/scale_lookup/quota_build.sh [rest]      (rest: skip the check and the 300 km map of k13, done)
set -uo pipefail
MAIN=${MAIN:-/home/leonard/git/ellipse-recog}
cd "$(dirname "$0")/../.."
export WORK_ROOT=$MAIN/data/work OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
Q=$MAIN/data/work/demos/quota
mkdir -p "$Q/logs" "$Q/tmp"
LOG=$Q/logs/build.log
r() { echo "$(date '+%F %T') start: $*" >> "$LOG"
      nice -n 10 "$MAIN/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH uv run python -u scripts/scale_lookup/quota.py "$@" \
          --tmpdir "$Q/tmp" >> "$LOG" 2>&1
      echo "$(date '+%F %T') exit $?: $*; disk free $(df -h /home | awk 'NR==2{print $4}')" >> "$LOG"; }
[ "${1:-}" = rest ] || r tables --qset n0526 --step 300 --quotas 256 --check
[ "${1:-}" = rest ] || r maps --qset k13 --steps jm300
# k13 at 1,000 km: not built. The plan's 162 parts have no engine caches on disk any more; the first build wrote 62 of
# them (20.8 GB, 0.2-1.0 GB each) before it was stopped and they were deleted: all would need about 55 GB of the shared
# disk (docs/scale_lookup.md section 15)
r links --qset k13,n0526 --steps own,100,300,1000,x100
r tables --qset k13 --step 300 --quotas 128,256,512
r tables --qset n0526 --step 300 --quotas 128,256,512
r tables --qset n0526 --step 1000 --quotas 128,256,512
r links --qset k13,n0526 --steps own,100,300,1000,x100
echo BUILD_DONE >> "$LOG"
