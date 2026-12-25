#!/usr/bin/env bash
# Map-size study with the third test F (docs/proof/f_forests_scale.md), all jobs in one chain:
#   f_scale_chain.sh a    map-only steps of the own maps, runs on the maps still on disk
#   f_scale_chain.sh b    joint maps built again on T9 (parts' engine caches, then the joint maps), runs, then the
#                         parts' engine caches of the set are deleted (T9 folder of this study only)
#   f_scale_chain.sh all  a, then b, then the table
set -uo pipefail
repo=/home/leonard/git/ellipse-recog
logs=$repo/data/work/demos/f_forests_scale/logs
t9=/media/leonard/T9/ellipse-recog/f_forests_scale
mkdir -p "$logs"
cd "$repo"
py() {   # memory GB, lock (none|shared), log name, arguments of f_scale.py
  local gb="$1" lock="$2" name="$3"; shift 3
  echo "$(date '+%F %T') start $name" >> "$logs/chain.log"
  if [ "$lock" = none ]; then
    scripts/tools/mem_run.sh "$gb" env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python -u scripts/proof/f_scale.py "$@" \
      >> "$logs/$name.log" 2>&1
  else
    scripts/tools/mem_run.sh "$gb" env -u PYTHONPATH OMP_NUM_THREADS=2 scripts/tools/gpu_lock.sh "$lock" \
      uv run python -u scripts/proof/f_scale.py "$@" >> "$logs/$name.log" 2>&1
  fi
  echo "$(date '+%F %T') end $name: exit $?" >> "$logs/chain.log"
}
phase_a() {
  for q in t_kitti00 t_dcc02 t_nclt0204 k13 n0526; do py 8 shared "null_$q" null --qset "$q"; done
  py 8 shared run_t_kitti00_own run --qset t_kitti00 --steps own
  py 8 shared run_t_dcc02_own run --qset t_dcc02 --steps own
  py 12 shared run_t_nclt0204_a run --qset t_nclt0204 --steps own+j1000
  py 8 shared run_k13 run --qset k13 --steps own+10+30+100
  py 12 shared run_n0526 run --qset n0526 --steps own+10+30+100+m300+tj1000
}
phase_b_set() {   # set, joint steps (comma)
  local q="$1" J="$2"
  py 10 none "parts_$q" parts --qset "$q" --steps "$J"
  for st in ${J//,/ }; do py 12 shared "joint_${q}_$st" joint --qset "$q" --steps "$st"; done
  for st in ${J//,/ }; do py 12 shared "run_${q}_$st" run --qset "$q" --steps "$st"; done
  echo "$(date '+%F %T') delete part engine caches of $q" >> "$logs/chain.log"
  pre=$(case "$q" in t_kitti00) echo ours_u_kitti;; t_dcc02) echo ours_u_mulran;; *) echo ours_u_nclt;; esac)
  find "$t9/parts/demos/boreas/engine" -maxdepth 1 -name "${pre}_*-map-*.npz" -delete 2>/dev/null
  df -h "$t9" | tail -1 >> "$logs/chain.log"
}
phase_b() {
  phase_b_set t_kitti00 j10,j30,j100,j316,j1000
  phase_b_set t_dcc02 j10,j30,j100,j316,j1000
  phase_b_set t_nclt0204 j10,j30,j100,j316
}
case "${1:-all}" in
  a) phase_a ;;
  b) phase_b ;;
  all) phase_a; phase_b ;;
esac
py 8 none table table
echo "$(date '+%F %T') chain done" >> "$logs/chain.log"
