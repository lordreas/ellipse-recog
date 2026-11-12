#!/usr/bin/env bash
# Retry loop for the TreeLoc++ tree observations of Wild-Places Venman V-01..V-04 (Google Drive, public folder of
# the TreeLoc++ release). Tries every missing file every 30 minutes; exits 0 as soon as all four sequences have
# tree_information.zip (a valid zip) and groundtruth.txt (not an HTML page); exits 3 at the end time (default 06:00).
# Run under the memory limit: scripts/tools/mem_run.sh 1 bash scripts/forest/venman_fetch.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
DL=data/datasets/forest_other/wild_places_treelocpp/download
LOG=data/work/demos/forest/logs/venman_fetch.log
STATUS=data/work/demos/_status/forest.md
END=${END:-$(date -d 'tomorrow 06:00' +%s)}
declare -A ID=(
  [V-01/tree_information.zip]=1IHv5Nv0_m5NThxJvyvXU5HR6cSPnwfEl [V-01/groundtruth.txt]=1OBA_XvpMSUFGXYXPzKCBfhmYkhxHC6x0
  [V-02/tree_information.zip]=1NBUzdJeG-NZgCZg2Nf__AE1JRPyBJWU0 [V-02/groundtruth.txt]=1A5u3HE9QvLZd_sKHlyMgSrX0eKhYvGIS
  [V-03/tree_information.zip]=1231OZRSgkUB5NiI3J6ZFzY2yAPECgRS_ [V-03/groundtruth.txt]=1gnx0I497-TdFsAOymVv1um140IUSXZNb
  [V-04/tree_information.zip]=1uB3yOu_Adqu5qOeLuRyT-rMyqXkNiffZ [V-04/groundtruth.txt]=1DMYdaXQ8M5LhR7XI6xNijbVJiGmJSQXO
)
mkdir -p $DL
valid() {  # file is complete: a zip that tests fine, or a text file that is not HTML
  case "$1" in
    *.zip) unzip -tq "$1" > /dev/null 2>&1 ;;
    *) [ -s "$1" ] && ! head -c 200 "$1" | grep -qi '<html\|<!doctype' ;;
  esac
}
while :; do
  missing=0
  for f in "${!ID[@]}"; do
    dst=$DL/$f
    valid "$dst" && continue
    mkdir -p "$(dirname "$dst")"
    curl -sL -m 1800 -A "Mozilla/5.0" -o "$dst.part" "https://drive.usercontent.google.com/download?id=${ID[$f]}&export=download&confirm=t"
    if valid "$dst.part"; then mv "$dst.part" "$dst"; echo "$(date +'%F %T') got $f ($(stat -c %s "$dst") bytes)" >> $LOG
    else rm -f "$dst.part"; missing=$((missing + 1)); fi
  done
  echo "$(date +'%F %T') missing $missing of ${#ID[@]}" >> $LOG
  if [ $missing -eq 0 ]; then
    echo "- $(date +'%Y-%m-%d %H:%M') Venman V-01..V-04 tree observations and ground truth downloaded (retry loop); running the 12 pairs." >> $STATUS
    exit 0
  fi
  if [ $(( $(date +%s) + 1800 )) -gt $END ]; then
    echo "- $(date +'%Y-%m-%d %H:%M') Venman retry loop ended at the end time: the Google Drive quota never reset ($missing of ${#ID[@]} files still refused); the 12 Venman pairs were not run." >> $STATUS
    exit 3
  fi
  sleep 1800
done
