#!/usr/bin/env bash
# Runs of docs/proof/branches_verification.md. Usage: branches_chain.sh reg|eq1|eq2
#   reg: regression of the final design (data/work/cleanup/regress.py) on the merge-base, the three branch heads,
#        devel and verify/runtime-both; comparisons; test suite of verify/runtime-both
#   eq1, eq2: equality runs of branch_eq.py (sets kitti00, nclt0204, dcc02), in two chains
set -u
M=/home/leonard/git/ellipse-recog
WT=$M/.claude/worktrees
V=/media/leonard/T9/ellipse-recog/verify_branches
MI=/tmp/claude-1000/s/500933519742/scratchpad/mirror
L=$M/data/work/proof_branches
mkdir -p "$V" "$MI" "$L"
SC=/tmp/claude-1000/s/500933519742/scratchpad/vb_scans      # scan_mirror.py: local copies of the scans read
export KITTI_ROOT=$SC/kitti NCLT_ROOT=$SC/nclt MULRAN_ROOT=$SC/mulran
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="env -u PYTHONPATH $M/.venv/bin/python"
run() { nice -n 10 "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 6 "$@"; }

declare -A REPO=([mb]=$WT/verify-mb [eng]=$WT/agent-a87429b5390c41c0e [fe]=$WT/agent-a26bfd188fd6af47c
                 [pr]=$WT/agent-a0e45faa66d85c757 [devel]=$WT/verify-devel [both]=$WT/verify-runtime-both)

reg() {
  cd "$M/data/work/cleanup"
  for t in mb eng fe pr devel both; do
    echo "regress $t start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
    run $PY regress.py run --repo "${REPO[$t]}" --tag "vb_$t" > "$L/regress_$t.log" 2>&1
    rc=$?; echo "regress $t end $(date +%T) exit $rc"
    rm -rf "vb_$t/forest/maps" "vb_$t/work"
  done
  for t in eng fe pr; do
    $PY regress.py compare vb_mb "vb_$t" > "$L/compare_mb_$t.txt" 2>&1
    $PY regress.py compare t5 "vb_$t" > "$L/compare_t5_$t.txt" 2>&1
  done
  $PY regress.py compare t5 vb_mb > "$L/compare_t5_mb.txt" 2>&1
  $PY regress.py compare vb_devel vb_both > "$L/compare_devel_both.txt" 2>&1
  $PY regress.py compare vb_mb vb_devel > "$L/compare_mb_devel.txt" 2>&1
  echo "pytest both start $(date +%T)"
  cd "$WT/verify-runtime-both"
  run env -u PYTHONPATH PYTHONPATH="$WT/verify-runtime-both/src" "$M/.venv/bin/python" -m pytest -q -p no:cacheprovider \
      > "$L/pytest_both.txt" 2>&1
  rc=$?; echo "pytest both end $(date +%T) exit $rc"
}

eq() {
  local t=$1 var=${2:-default}
  local tag="$t"; [ "$var" = fallback ] && tag="${t}_fallback"
  echo "eq $tag start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  run $PY "$M/scripts/proof/branch_eq.py" run --repo "${REPO[$t]}" --out "$V/$tag" --mirror "$MI/$tag" \
      --variant "$var" > "$L/eq_$tag.log" 2>&1
  rc=$?; echo "eq $tag end $(date +%T) exit $rc"
  rm -rf "$MI/$tag"
}

case "$1" in
  reg) reg ;;
  eq1) eq mb; eq eng; eq fe; eq fe fallback ;;
  eq2) eq devel; eq both; eq pr ;;
esac
echo "chain $1 done $(date +%T)"
