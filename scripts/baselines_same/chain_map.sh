#!/usr/bin/env bash
# Experiment 2 jobs, one after the other (docs/baselines_same_and_mapthreshold.md): map-only statistics of every test
# map and the similarity re-run of the stored native rows. Shared GPU lock, 8 GB, 2 threads per job.
#   scripts/baselines_same/chain_map.sh native|same
set -uo pipefail
main="/home/leonard/git/ellipse-recog"
here="$main/scripts/baselines_same"
set_="$1"
logd="$main/data/work/demos/baselines_same/logs"
mkdir -p "$logd"
py_main="$main/.venv/bin/python"
py_egonn="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"
job() {
  local py="$1"; shift
  echo "$(date +%F_%T) start $*" >> "$logd/chain_map_${set_}.log"
  "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 EGONN_DEVICE=cuda EGONN_THREADS=2 "$py" "$here/map_threshold.py" "$@" \
    >> "$logd/jobs_map_${set_}.log" 2>&1
  echo "$(date +%F_%T) exit $? $*" >> "$logd/chain_map_${set_}.log"
}
job "$py_main" mapstat --method bevplace --set "$set_"
job "$py_main" mapstat --method sc --set "$set_"
job "$py_egonn" mapstat --method egonn --set "$set_"
if [ "$set_" = native ]; then
  for b in kgl klc mlc mxs nclt sejong; do
    job "$py_main" simrerun --method bevplace --bench $b
    job "$py_egonn" simrerun --method egonn --bench $b
  done
fi
echo "$(date +%F_%T) done" >> "$logd/chain_map_${set_}.log"
