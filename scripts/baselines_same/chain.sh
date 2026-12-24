#!/usr/bin/env bash
# Experiment 1 jobs in two lanes (docs/baselines_same_and_mapthreshold.md): lane "main" (Scan Context and BEVPlace++,
# repository environment) and lane "egonn" (EgoNN, env/me_gpu). Each job: shared GPU lock, 8 GB memory limit, 2 threads.
#   scripts/baselines_same/chain.sh dev     development runs, then the map tables of the test maps
#   scripts/baselines_same/chain.sh test    test runs (after the thresholds are frozen and committed)
# Jobs whose output exists are skipped by same.py; a failed job is logged and the lane goes on.
set -uo pipefail
main="/home/leonard/git/ellipse-recog"
here="$main/scripts/baselines_same"
phase="$1"
logd="$main/data/work/demos/baselines_same/logs"
mkdir -p "$logd"
py_main="$main/.venv/bin/python"
py_egonn="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"

lane() {
  local env="$1" py="$2"; shift 2
  local plan="$logd/plan_${phase}_${env}.txt"
  env -u PYTHONPATH "$py_main" "$here/same.py" plan --phase "$phase" --env "$env" > "$plan"
  if [ "$phase" = dev ]; then
    env -u PYTHONPATH "$py_main" "$here/same.py" plan --phase test --env "$env" | grep -E '^(table|tmerge) ' >> "$plan"
  fi
  local n=0 total
  total=$(wc -l < "$plan")
  while read -r job; do
    n=$((n + 1))
    echo "$(date +%F_%T) start $n/$total $job" >> "$logd/chain_${phase}_${env}.log"
    "$main/scripts/tools/gpu_lock.sh" shared "$main/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH OMP_NUM_THREADS=2 \
      MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 EGONN_DEVICE=cuda EGONN_THREADS=2 "$py" "$here/same.py" $job \
      >> "$logd/jobs_${phase}_${env}.log" 2>&1
    echo "$(date +%F_%T) exit $? $n/$total $job" >> "$logd/chain_${phase}_${env}.log"
  done < "$plan"
  echo "$(date +%F_%T) lane done" >> "$logd/chain_${phase}_${env}.log"
}

lane main "$py_main" &
lane egonn "$py_egonn" &
wait
echo "$(date +%F_%T) $phase done" >> "$logd/chain_${phase}.log"
