#!/usr/bin/env bash
# Try the MARS-LVIG download again later: at most $TRIES checks, $WAIT s apart. A check is a plain GET stopped after
# 3 s; the host answers either the file (application/octet-stream) or its "Quota exceeded" page (text/html).
# When the file is offered, run fetch_mars_lvig.sh for the given sequences and stop. Never works around a refusal.
# Usage: scripts/aerial/fetch_mars_lvig_later.sh AMtown02 AMtown03 ...
set -uo pipefail
TRIES=${TRIES:-4}
WAIT=${WAIT:-5400}
HERE=$(dirname "$0")
ID_FIRST=$(grep -o -E "\[$1\]=[A-Za-z0-9_-]+" "$HERE/fetch_mars_lvig.sh" | sed 's/.*=//')
for k in $(seq 1 "$TRIES"); do
  ct=$(curl -sS -L -D - -o /dev/null --max-time 3 \
       "https://drive.usercontent.google.com/download?id=${ID_FIRST}&export=download&confirm=t" 2>/dev/null \
       | grep -i '^content-type' | tail -1 | tr -d '\r')
  echo "$(date '+%F %T') check $k of $TRIES ($1): $ct"
  if echo "$ct" | grep -q octet-stream; then
    bash "$HERE/fetch_mars_lvig.sh" "$@"
    exit 0
  fi
  [ "$k" -lt "$TRIES" ] && sleep "$WAIT"
done
echo "$(date '+%F %T') host still refuses after $TRIES checks: stop"
