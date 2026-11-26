#!/usr/bin/env bash
# Download UAV-VisLoc flight archives from Zenodo (record 19603534, open access, "academic research use only").
# One file at a time, resumable, at most 3 attempts per file; on HTTP 429 (rate limit) wait 10 min once, then stop.
# Usage: scripts/aerial/fetch_uav_visloc.sh 06 10 18 ...
set -uo pipefail
DEST=${DEST:-/media/leonard/T9/ellipse-recog/datasets/uav_visloc}
mkdir -p "$DEST"
for k in "$@"; do
  url="https://zenodo.org/api/records/19603534/files/${k}.zip/content"
  out="$DEST/${k}.zip"
  for attempt in 1 2 3; do
    code=$(curl -sS -f -L -C - --retry 2 --speed-limit 100000 --speed-time 120 -o "$out" -w '%{http_code}' "$url")
    rc=$?
    if [ $rc -eq 0 ]; then break; fi
    echo "$(date +%T) ${k}.zip: curl exit $rc, http $code (attempt $attempt)"
    if [ "$code" = "429" ]; then sleep 600; else sleep 30; fi
  done
  echo "$(date +%T) ${k}.zip: $(stat -c %s "$out" 2>/dev/null || echo 0) bytes"
done
