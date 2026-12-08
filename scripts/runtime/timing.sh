#!/usr/bin/env bash
# Full-chain timing on the development sets (docs/runtime_cuda.md section 10): every row under the exclusive GPU lock,
# one short job per row. Usage: scripts/runtime/timing.sh <tag> [sets] [rows]
#   rows: ours ours_acc bev sc (default all); OPTS="fast_nms" adds options to the rows of ours; FE=gpuh: the front-end
#   with the OpenCV corner step.
set -uo pipefail
cd "$(dirname "$0")/../.."
tag="${1:?tag}"; sets="${2:-kitti nclt mulran}"; rows="${3:-ours ours_acc bev sc}"
N="${N:-400}"; REPS="${REPS:-3}"
o=(); [ -n "${OPTS:-}" ] && o=(--opts "$OPTS")
for s in $sets; do
  for r in $rows; do
    case "$r" in
      ours) a=(ours --set "$s" --fe "${FE:-gpu}" --engine subf "${o[@]}") ;;
      ours_acc) a=(ours --set "$s" --fe "${FE:-gpu}" --engine subf --acc "${o[@]}") ;;
      bev) a=(bev --set "$s") ;;
      sc) a=(sc --set "$s") ;;
      *) echo "row $r?"; continue ;;
    esac
    scripts/runtime/run.sh exclusive "t_${s}_${r}${tag}" scripts/runtime/chain.py "${a[@]}" --n "$N" --reps "$REPS" \
        --tag "$tag"
  done
done
