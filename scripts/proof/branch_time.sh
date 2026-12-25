#!/usr/bin/env bash
# Step 5 of docs/proof/branches_verification.md: devel against verify/runtime-both, 200 KITTI 13 queries each, in one
# exclusive GPU lock hold (about 2 minutes), 3 threads.
set -u
M=/home/leonard/git/ellipse-recog
V=/media/leonard/T9/ellipse-recog/verify_branches
MI=/tmp/claude-1000/s/500933519742/scratchpad/mirror
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 M V MI
inner() {
  echo "lock taken $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
  for t in devel runtime-both; do
    "$M/scripts/tools/mem_run.sh" 6 env -u PYTHONPATH "$M/.venv/bin/python" "$M/scripts/proof/branch_time.py" time \
      --repo "$M/.claude/worktrees/verify-$t" --scans "$V/k13_scans.npz" --out "$V/time/$t" --mirror "$MI/time_$t"
  done
  echo "lock released $(date +%T); load $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f inner
"$M/scripts/tools/gpu_lock.sh" exclusive bash -c inner
rm -rf "$MI"/time_*
