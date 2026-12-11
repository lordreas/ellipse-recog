#!/usr/bin/env bash
# GPU jobs of the quota ablation (docs/scale_lookup.md section 15). Answers: 1,000 queries per (set, step, quota), table
# form x8 (bench.py run on cached landmarks); shared GPU lock below 4 GB of GPU memory, exclusive lock (holds of a few
# minutes) above. Diagnosis (ORACLE): robust_diag.py with the quota. 10 GB memory limit, 3 threads, nice 10.
#   scripts/scale_lookup/quota_gpu.sh null|shared1|shared2|exclusive|diag-shared|diag-exclusive
# (k13 has no 1,000 km map: docs/scale_lookup.md section 15)
set -uo pipefail
MAIN=${MAIN:-/home/leonard/git/ellipse-recog}
cd "$(dirname "$0")/../.."
export WORK_ROOT=$MAIN/data/work OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
LOG=$MAIN/data/work/demos/quota/logs/gpu.log
mkdir -p "$(dirname "$LOG")"
py() { env -u PYTHONPATH uv run python -u scripts/scale_lookup/quota.py "$@"; }
job() {   # job <lock> <args...>: one quota.py call under the lock
    local lk=$1; shift
    echo "$(date '+%F %T') start ($lk): $*" >> "$LOG"
    nice -n 10 "$MAIN/scripts/tools/gpu_lock.sh" "$lk" "$MAIN/scripts/tools/mem_run.sh" 10 env -u PYTHONPATH uv run python -u \
        scripts/scale_lookup/quota.py "$@" >> "$LOG" 2>&1
    echo "$(date '+%F %T') exit $?: $*" >> "$LOG"
}
group() { # group "<args 1>" "<args 2>" ...: several runs in one exclusive hold
    echo "$(date '+%F %T') start (exclusive group): $*" >> "$LOG"
    local cmds=""
    for c in "$@"; do cmds+="$MAIN/scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python -u scripts/scale_lookup/quota.py $c >> $LOG 2>&1; "; done
    nice -n 10 "$MAIN/scripts/tools/gpu_lock.sh" exclusive bash -c "$cmds"
    echo "$(date '+%F %T') exit $?: group" >> "$LOG"
}
case ${1:?phase} in
    null)
        for q in k13 n0526; do job shared nullstat --qset $q --quota 128; done ;;
    shared1)       # maps with a full engine cache: the table of 512 is built at the first load
        for q in k13 n0526; do for st in own 100 x100; do job shared run --qset $q --step $st --quota 512; done; done ;;
    shared2)       # 300 km (tables of quota.py tables)
        job shared run --qset k13 --step 300 --quota 128
        job shared run --qset k13 --step 300 --quota 256
        job shared run --qset n0526 --step 300 --quota 128
        job shared run --qset k13 --step 300 --quota 512
        job shared run --qset n0526 --step 300 --quota 512 ;;
    exclusive)
        # n0526 1,000 km: quota 128 only (the table of 128 derived from the stored table of 256, quota.py derive; the
        # table of 512 needs the engine caches of the plan's parts, which are not on disk)
        group "run --qset n0526 --step 1000 --quota 128" ;;
    diag-one)      # diag-one <qset> <step> <quota> (shared lock)
        job shared diag --qset "$2" --step "$3" --quota "$4" ;;
    diag-shared)   # own, 100 and 300 km
        for q in k13 n0526; do
            for st in own 100; do for k in 128 512; do job shared diag --qset $q --step $st --quota $k; done; done
            job shared diag --qset $q --step 300 --quota 128
            job shared diag --qset $q --step 300 --quota 512
        done
        job shared diag --qset k13 --step 300 --quota 256
        job shared diag --qset n0526 --step 300 --quota 256 ;;
    diag-exclusive)
        group "diag --qset n0526 --step 1000 --quota 128" ;;
    *) echo "unknown phase" >&2; exit 2 ;;
esac
echo "$(date '+%F %T') phase $1 done" >> "$LOG"
