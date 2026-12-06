#!/usr/bin/env bash
# The whole test suite of this checkout; log and exit code in the study's logs folder.
cd "$(dirname "$0")"
log="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}/data/work/demos/selectivity/logs/pytest_all.log"
./pytest.sh tests -p no:warnings > "$log" 2>&1
echo "pytest exit $?" >> "$log"
tail -n 5 "$log"
