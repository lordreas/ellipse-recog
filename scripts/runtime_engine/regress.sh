#!/usr/bin/env bash
# Regression of the final design (data/work/cleanup/regress.py, main checkout) with this worktree as --repo, then the
# comparison against the rows of tag t5 (docs/cleanup_plan.md section 5: 1,382 rows, 0 differences).
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
tag="$1"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
SM=/tmp/claude-1000/s/500933519742/scratchpad/scan_mirror      # links to local copies of the scans read (scan_mirror.py)
[ -d "$SM/kitti" ] && export KITTI_ROOT="$SM/kitti" NCLT_ROOT="$SM/nclt"
cd "$M/data/work/cleanup"
"$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 6 env -u PYTHONPATH "$M/.venv/bin/python" regress.py run --repo "$W" --tag "$tag" > "$M/data/work/cleanup/log_$tag.txt" 2>&1
env -u PYTHONPATH "$M/.venv/bin/python" regress.py compare t5 "$tag" > "$M/data/work/cleanup/compare_$tag.txt" 2>&1
cat "$M/data/work/cleanup/compare_$tag.txt"
