#!/usr/bin/env bash
# merge/runtime timing of 2026-12-29: devel cb42d3f9 against merge/runtime with the timing scripts of the series.
#  1. engine and decision per stage (scripts/runtime_engine/timing.sh: k13, k13j100, n0526; single and accumulated)
#  2. full chain and front-end per stage (scripts/runtime_frontend/timing.sh: kitti, nclt; one hold per set)
#  3. full chain against the 100 km joint map (chain_time.py --map kitti_j100), both codes in one hold
#  4. odometry (odo_var.py as odo_time.sh, 3 threads, first 1000 scans of 2024-12-04-14-34), processor only
set -u
M=/home/leonard/git/ellipse-recog
WT=$M/.claude/worktrees
DV=$WT/mr-devel-cb42d3f9
MR=$WT/agent-aaeea6867877ccfe9
V=/media/leonard/T9/ellipse-recog/merge_runtime_20261229
S=/tmp/claude-1000/s/500933519742/scratchpad/merge_rt
export RTE_OUT=$V/profile RTF_ROOT=$V/rtf RTF_LOCAL=$S/rtf_local
mkdir -p "$RTE_OUT" "$RTF_LOCAL"
# the devel tree gets the engine timing scripts of the series (untracked copy; engine_prof.py puts its tree's src first)
mkdir -p "$DV/scripts/runtime_engine" && cp "$MR"/scripts/runtime_engine/*.py "$DV/scripts/runtime_engine/"

echo "== 1 engine $(date +%T)"
"$MR/scripts/runtime_engine/timing.sh" "$DV" devel k13 k13j100 n0526
"$MR/scripts/runtime_engine/timing.sh" "$MR" mr k13 k13j100 n0526

echo "== 2 front-end and full chain $(date +%T)"
"$MR/scripts/runtime_frontend/timing.sh" "$DV/src" mr29 kitti nclt

echo "== 3 full chain 100 km map $(date +%T)"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 M DV MR
inner() {
  echo "lock taken $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
  py() { "$M/scripts/tools/mem_run.sh" 8 env -u PYTHONPATH PYTHONPATH="$1" RTF_SRC="$1" "$M/.venv/bin/python" "${@:2}"; }
  py "$DV/src" "$MR/scripts/runtime_frontend/chain_time.py" --set kitti --map kitti_j100 --tag before_mr29
  py "$MR/src" "$MR/scripts/runtime_frontend/chain_time.py" --set kitti --map kitti_j100 --tag after_mr29
  echo "lock released $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f inner
"$M/scripts/tools/gpu_lock.sh" exclusive bash -c inner

echo "== 4 odometry $(date +%T)"
export ODO_THREADS=3
for v in ds0.25_it30 ds0.5_it30_sk3; do     # sk3: the registrations (and time) of the causal sk3c
  echo "$v start $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$M/scripts/tools/mem_run.sh" 2.5 env -u PYTHONPATH PYTHONPATH="$MR/src" RTE_OUT="$V/odo_time" "$M/.venv/bin/python" \
    "$MR/scripts/proof/merge_rt_odo.py" "$MR" run rt 2024-12-04-14-34 --n 1000 --variants "$v" | grep '^{'
done
rm -rf "$RTF_LOCAL"
echo "timing chain done $(date +%T)"
