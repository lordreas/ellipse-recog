#!/bin/bash
# Append one progress line (or the lines of a file with -f) to data/work/demos/_status/lamaria.md of the main checkout.
# Usage: scripts/lamaria/status.sh "text"   |   scripts/lamaria/status.sh -f <file>
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
F=$MAIN/data/work/demos/_status/lamaria.md
if [ "$1" = -f ]; then
  cat "$2" >> "$F"
else
  echo "- $(date '+%F %H:%M') $*" >> "$F"
fi
