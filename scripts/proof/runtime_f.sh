#!/usr/bin/env bash
# Run time of the final design with and without the third test F (docs/proof/runtime_f.md). One timed process at a
# time, exclusive GPU lock, memory limit as the stored time runs (10 GB), 4 threads on cores 0-5 (job.sh, night).
# Before and after each set: vmstat 5 3 and nvidia-smi into the quiet log. Usage: SETS="kgl klc" runtime_f.sh
set -u
cd "$(dirname "$0")/../.."
OUT=${RUNTIME_F_OUT:-/media/leonard/T9/ellipse-recog/runtime_f}
mkdir -p $OUT/logs
Q=$OUT/logs/quiet.log
quiet() {
  { echo "== $(date +%F_%T) $1"
    vmstat 5 3
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    df -h / $OUT | tail -n 2; } >> $Q 2>&1
}
for s in ${SETS:-sejong kgl mxs nclt klc mlc}; do
  quiet "before $s"
  scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=4 \
    taskset -c 0-5 .venv/bin/python scripts/proof/runtime_f.py run --set $s > $OUT/logs/run_$s.log 2>&1
  echo "exit $?" >> $OUT/logs/run_$s.log
  quiet "after $s"
done
echo "$(date +%F_%T) RUNTIME_F_CHAIN_DONE ${SETS:-all}" >> $Q
