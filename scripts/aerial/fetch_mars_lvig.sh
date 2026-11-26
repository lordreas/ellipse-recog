#!/usr/bin/env bash
# Download MARS-LVIG bags from the dataset's public Google Drive folder "Dataset_ROS_bags"
# (https://drive.google.com/drive/folders/1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas, linked on https://mars.hku.hk/dataset.html;
# the per-file links on that page return 404 since the files were re-uploaded). No login, no key.
# One file at a time, resumable (curl -C -), at most 3 attempts per file, then stop (never work around a refusal).
# Usage: scripts/aerial/fetch_mars_lvig.sh AMtown02 AMtown03 ...
# Files land in $DEST (default /media/leonard/T9/ellipse-recog/datasets/mars_lvig/<name>.bag).
set -uo pipefail
DEST=${DEST:-/media/leonard/T9/ellipse-recog/datasets/mars_lvig}
declare -A ID=(
  [AMtown01]=1mXEWG8sxR0V0JHaSD-upAgK21Ge6ybNa [AMtown02]=15bio33_AMrumJM-zZCzvdo9P1JBirhcQ
  [AMtown03]=1m6-Um5Jd3mLRKHpBlKgGbtoV-kPv4eKa [AMvalley01]=1NTecR3tb2-NYZDPH_p94bFy3lYmsQ53b
  [AMvalley02]=1g5YQ6Po0gF_HhcJ24A03AJOOrybmSjOJ [AMvalley03]=18B2yu7HHPHd-Wy3HHgAC74_5FsgBK7F3
  [HKairport01]=1dj_7Htdb1rtRsiQ-HqcndrBxV4GOr_2H [HKairport02]=1hxSdFyULhS2MlVG5Aba9YWFc9DambsuA
  [HKairport03]=1V2Z8eUuVOanpdZiga7LcskgzfJD3gEqn [HKairport_GNSS01]=1F61oziWPbeaqP5fFtuiqvl_3BvrvWwz0
  [HKairport_GNSS02]=1OVFhhpkFReSy7j1AYIYQG4rbWL_ZRP-3 [HKairport_GNSS03]=1ORuC3xyi7yonIzD8mTmKDWRU0T6snu9n
  [HKisland01]=1nhX7hGyjCaoIfqc2b3PhAaHHu2Vv8wOQ [HKisland02]=1CPOE1y6fVz20f4tbFv44TWMatihb8JTZ
  [HKisland03]=1Now3Dz8UIHkwya8YvoJYHzukEWEBAobB [HKisland_GNSS01]=1YG22xjU6q-AECsizsrshgfgq0lUWDe7j
  [HKisland_GNSS02]=1UDcZgElsNepsJXgE9Wx1djHrLNiNwqyP [HKisland_GNSS03]=136xN27vdpUe88NugHhPKArZBveiYD3hj
)
mkdir -p "$DEST"
for name in "$@"; do
  id=${ID[$name]:?unknown sequence $name}
  url="https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
  total=$(curl -sS -L -r 0-0 -D - -o /dev/null --max-time 60 "$url" | grep -i '^content-range' | sed 's/.*\///' | tr -d '\r')
  if [ -z "$total" ]; then echo "$(date +%T) $name: no size from the host (refused?)"; continue; fi
  out="$DEST/$name.bag"
  for attempt in 1 2 3; do
    have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    [ "$have" -ge "$total" ] && break
    # the host answers either the file or a "Quota exceeded" page (HTML); never write the page into the bag
    ct=$(curl -sS -L -D - -o /dev/null --max-time 3 "$url" 2>/dev/null | grep -i '^content-type' | tail -1 | tr -d '\r')
    if ! echo "$ct" | grep -q octet-stream; then echo "$(date +%T) $name: refused by the host ($ct)"; break; fi
    echo "$(date +%T) $name: attempt $attempt, have $have of $total bytes"
    curl -sS -f -L -C - --retry 2 --speed-limit 100000 --speed-time 120 -o "$out" "$url"
    if [ "$(head -c 13 "$out")" != "#ROSBAG V2.0" ] && [ "$(head -c 12 "$out")" != "#ROSBAG V2.0" ]; then
      echo "$(date +%T) $name: not a bag, removed"; rm -f "$out"; break
    fi
    sleep 30
  done
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$have" -eq "$total" ]; then echo "$(date +%T) $name: done $have bytes"; else echo "$(date +%T) $name: INCOMPLETE $have of $total"; fi
done
