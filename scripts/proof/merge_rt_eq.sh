#!/usr/bin/env bash
# merge/runtime checks of 2026-12-29: scan mirror, test suite, regression and equality, devel cb42d3f9 against
# merge/runtime (after scripts/proof/branches_chain.sh of 2026-12-25).
set -u
M=/home/leonard/git/ellipse-recog
WT=$M/.claude/worktrees
V=/media/leonard/T9/ellipse-recog/merge_runtime_20261229
S=/tmp/claude-1000/s/500933519742/scratchpad/merge_rt
L=$V/logs
PY="env -u PYTHONPATH $M/.venv/bin/python"
declare -A REPO=([devel]=$WT/mr-devel-cb42d3f9 [mr]=$WT/agent-aaeea6867877ccfe9)
run() { nice -n 10 "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 6 "$@"; }

echo "mirror start $(date +%T)"
(cd "$S" && $PY "$M/scripts/proof/scan_mirror.py" "$S/scans_links" "$V/scans") > "$L/mirror.log" 2>&1
echo "mirror end $(date +%T) exit $?"
export KITTI_ROOT=$S/scans_links/kitti NCLT_ROOT=$S/scans_links/nclt MULRAN_ROOT=$S/scans_links/mulran
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "pytest mr start $(date +%T)"
(cd "${REPO[mr]}" && run env -u PYTHONPATH PYTHONPATH="${REPO[mr]}/src" "$M/.venv/bin/python" -m pytest -q \
    -p no:cacheprovider > "$L/pytest_mr.txt" 2>&1)
echo "pytest mr end $(date +%T) exit $?"

cd "$M/data/work/cleanup"
for t in devel mr; do
  echo "regress $t start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  run $PY regress.py run --repo "${REPO[$t]}" --tag "mr29_$t" > "$L/regress_$t.log" 2>&1
  echo "regress $t end $(date +%T) exit $?"
  rm -rf "mr29_$t/forest/maps" "mr29_$t/work"
done
$PY regress.py compare mr29_devel mr29_mr > "$L/compare_devel_mr.txt" 2>&1

eq() {
  local t=$1 var=${2:-default}
  local tag="$t"; [ "$var" = fallback ] && tag="${t}_fallback"
  echo "eq $tag start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  run $PY "$M/scripts/proof/branch_eq.py" run --repo "${REPO[$t]}" --out "$V/eq/$tag" --mirror "$S/mirror/$tag" \
      --variant "$var" > "$L/eq_$tag.log" 2>&1
  echo "eq $tag end $(date +%T) exit $?"
  rm -rf "$S/mirror/$tag"
}
eq devel; eq mr; eq mr fallback
$PY "$M/scripts/proof/branch_eq.py" compare "$V/eq/devel" "$V/eq/mr" > "$L/eqcmp_devel_mr.txt" 2>&1
$PY "$M/scripts/proof/branch_eq.py" compare "$V/eq/devel" "$V/eq/mr_fallback" > "$L/eqcmp_devel_mr_fallback.txt" 2>&1
echo "chain done $(date +%T)"
