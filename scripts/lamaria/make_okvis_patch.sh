#!/bin/bash
# The loop-closure log option as a patch against the main checkout's OKVIS2-X working tree (apply in the submodule
# with `git apply scripts/lamaria/okvis_lc_log.patch` from external/okvis2-x, branch wip/lf/localization).
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
OUT=$REPO/scripts/lamaria/okvis_lc_log.patch
: > "$OUT"
for f in okvis_frontend/include/okvis/Frontend.hpp okvis_frontend/src/Frontend.cpp; do
  (cd "$MAIN/external/okvis2-x" && diff -u --label "a/$f" --label "b/$f" "$f" "$REPO/external/okvis2-x/$f") >> "$OUT"
done
wc -l "$OUT"
