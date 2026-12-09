#!/usr/bin/env bash
# MulRan Sejong as a test set (docs/baseline_scale.md section 5): map Sejong01, queries Sejong02 (MulRan across
# sessions, xs.py), frozen designs, each run once. Control: Sejong02 against the control map DCC01 (every 10th query),
# and every 10th DCC02 query against the Sejong01 map (tag _ctlSejong01). Then the map-only statistics of ours on the
# Sejong01 map and the timed runs (400 evenly spread queries, exclusive lock, a few minutes each).
# GPU jobs under the shared lock in pieces of a few minutes (ours: 4 query chunks).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
main=/home/leonard/git/ellipse-recog
logd="$main/data/work/demos/baseline_scale/logs"; mkdir -p "$logd"
lb="$here/../lidar_benchmarks"
cd "$lb"
py="$main/.venv/bin/python"; pye="$main/data/work/demos/spires_baselines/env/me_gpu/bin/python"
E=(env -u PYTHONPATH WORK_ROOT=$main/data/work OMP_NUM_THREADS=3)
log() { echo "$(date '+%F %T') $*" >> "$logd/sejong_runs.log"; }
cpu() { "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "$@" >> "$logd/sejong_$1_$2.log" 2>&1; }
gpu() { "$main/scripts/tools/gpu_lock.sh" "$1" "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "${@:2}"; }
X="xs.py run --data mulran"
own=(--map Sejong01 --qseqs Sejong02)
ctl=(--qseqs Sejong02 --control)
oth=(--map Sejong01 --qseqs DCC02 --tag _ctlSejong01 --qstride 10)
log "start"
"$main/scripts/tools/mem_run.sh" 10 "${E[@]}" "$py" -c "import data as D; m = D.dataset('mulran'); [print(s, m.n(s)) for s in ('Sejong01', 'Sejong02')]" >> "$logd/sejong_runs.log" 2>&1
# baselines
for m in sc std btc; do
  for args in "${own[*]}" "${ctl[*]}" "${oth[*]}"; do
    "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "$py" $X --method $m $args >> "$logd/sejong_$m.log" 2>&1; log "$m $args exit $?"
  done
done
for m in bevplace egonn; do
  p="$py"; [ "$m" = egonn ] && p="$pye"
  for args in "${own[*]}" "${ctl[*]}" "${oth[*]}"; do
    gpu shared env EGONN_DEVICE=cuda "$p" $X --method $m $args >> "$logd/sejong_$m.log" 2>&1; log "$m $args exit $?"
  done
done
# ours: single scan (final design) and accumulation
for m in ours_uf ours_ufa; do
  for c in 0 1 2 3; do
    gpu shared "$py" $X --method $m "${own[@]}" --chunk $c/4 >> "$logd/sejong_$m.log" 2>&1; log "$m own chunk $c exit $?"
  done
  gpu shared "$py" $X --method $m "${ctl[@]}" >> "$logd/sejong_$m.log" 2>&1; log "$m control exit $?"
  gpu shared "$py" $X --method $m "${oth[@]}" >> "$logd/sejong_$m.log" 2>&1; log "$m other-place control exit $?"
done
# map-only statistics of the Sejong01 map (single scan and accumulated views)
for mo in final final_accr; do
  gpu shared "$py" map_null.py accstep --mode $mo --data mulran --key ours_u_Sejong01 >> "$logd/sejong_mapstep.log" 2>&1; log "accstep $mo exit $?"
done
# timed runs: 400 evenly spread queries, exclusive lock
for m in ours_uf ours_ufa bevplace egonn; do
  p="$py"; [ "$m" = egonn ] && p="$pye"
  gpu exclusive env EGONN_DEVICE=cuda "$p" $X --method $m "${own[@]}" --sample 400 --tag _time >> "$logd/sejong_time.log" 2>&1; log "time $m exit $?"
done
for m in sc std btc; do
  "$main/scripts/tools/mem_run.sh" 10 "${E[@]}" taskset -c 0-2 "$py" $X --method $m "${own[@]}" --sample 400 --tag _time >> "$logd/sejong_time.log" 2>&1; log "time $m exit $?"
done
log "end"
