#!/bin/bash
# prep.py for several runs in turn (one processor thread each; memory limit 10 GB).
# Usage: scripts/lamaria/prep_all.sh <sequence> ...
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
for s in "$@"; do
  /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh 10 "$HERE/py.sh" "$HERE/prep.py" "$s"
done
