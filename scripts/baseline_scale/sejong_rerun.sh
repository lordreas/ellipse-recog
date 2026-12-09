#!/usr/bin/env bash
# Sejong runs that failed in sejong_runs.sh: BEVPlace++ own queries (killed at 10 GB; now in 4 query chunks), STD own,
# other-place control and timed run (killed at 10 GB with 17,536 key frames at 1 m; now the 2 m rule of NCLT).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"
cd "$here/../lidar_benchmarks"
py="$main/.venv/bin/python"
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work OMP_NUM_THREADS=3)
log() { echo "$(date '+%F %T') $*" >> "$logd/sejong_runs.log"; }
X="xs.py run --data mulran"
for c in 0 1 2 3; do
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "$py" $X --method bevplace \
    --map Sejong01 --qseqs Sejong02 --chunk $c/4 >> "$logd/sejong_bevplace.log" 2>&1; log "rerun bevplace own chunk $c exit $?"
done
for args in "--map Sejong01 --qseqs Sejong02" "--map Sejong01 --qseqs DCC02 --tag _ctlSejong01 --qstride 10" \
            "--map Sejong01 --qseqs Sejong02 --sample 400 --tag _time"; do
  "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "$py" $X --method std $args >> "$logd/sejong_std.log" 2>&1
  log "rerun std $args exit $?"
done
log "rerun end"
