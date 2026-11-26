#!/usr/bin/env bash
# Retry loop for the MCD (Multi-Campus Dataset) files that the Commerge comparison needs (docs/lidar_commerge.md):
# the Livox Mid-70 bags of ntu_day_01, ntu_day_02, ntu_day_10, their discrete ground truth (pose_inW.csv) and the
# calibration of the all-terrain vehicle. All files are public on Google Drive (no login); the owner's download quota
# was exceeded on 2026-11-26, so every missing file is tried every 30 minutes until the end time (default: 30 h).
# Files go to the external drive (exFAT; coordinator, 2026-11-26 15:3x); no download when that drive has less than
# 50 GB free (its download limit is 300 GB; about 1.05 GB here). Results stay on the internal disk (data/work).
#   scripts/tools/mem_run.sh 1 bash scripts/commerge/mcd_fetch.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=${MCD_ROOT:-/media/leonard/T9/ellipse-recog/datasets/mcd}
LOG=/home/leonard/git/ellipse-recog/data/work/demos/commerge/logs/mcd_fetch.log
END=${END:-$(( $(date +%s) + 30 * 3600 ))}
declare -A ID=(
  [ntu_day_01/ntu_day_01_mid70.bag]=1p7JCvUKh9BgKNPnt-SeC7oQgZ4S863KQ
  [ntu_day_01/pose_inW.csv]=1Pdj4_0SRES4v9WiyCVp8dYMcRvE8X3iH
  [ntu_day_02/ntu_day_02_mid70.bag]=1y5vLjnwNI1Aj0uMp3HCsHm-HOfZbBC5h
  [ntu_day_02/pose_inW.csv]=1fB-AJx6jRwEWhJ0jVLlWkc38PpKCMTNy
  [ntu_day_10/ntu_day_10_mid70.bag]=10Pmtu6SlBGd2gzvu8OHm96eRVbR4lOTB
  [ntu_day_10/pose_inW.csv]=11DKcJWgMFjuJlvp3Ez6bFpwtTvq42JBY
  [calib/calib_atv.yaml]=1zVTBqh4cA1DciWBj5n7BGiexbfan1BBL
)
mkdir -p "$ROOT" "$(dirname "$LOG")"
valid() {  # a bag starts with "#ROSBAG"; a text file must not be an HTML page
  case "$1" in
    *.bag) [ "$(head -c 7 "$1")" = "#ROSBAG" ] ;;
    *) [ -s "$1" ] && ! head -c 200 "$1" | grep -qi '<html\|<!doctype' ;;
  esac
}
while :; do
  missing=0
  for f in "${!ID[@]}"; do
    dst=$ROOT/$f
    valid "$dst" && continue
    free_gb=$(df --output=avail -BG "$ROOT" | tail -1 | tr -dc 0-9)
    if [ "$free_gb" -lt 50 ]; then
      echo "$(date +'%F %T') only ${free_gb} GB free: no download" >> "$LOG"; missing=$((missing + 1)); continue
    fi
    mkdir -p "$(dirname "$dst")"
    curl -sL -m 3600 -A "Mozilla/5.0" -o "$dst.part" \
      "https://drive.usercontent.google.com/download?id=${ID[$f]}&export=download&confirm=t"
    if valid "$dst.part"; then mv "$dst.part" "$dst"; echo "$(date +'%F %T') got $f ($(stat -c %s "$dst") bytes)" >> "$LOG"
    else rm -f "$dst.part"; missing=$((missing + 1)); fi
  done
  echo "$(date +'%F %T') missing $missing of ${#ID[@]}" >> "$LOG"
  [ $missing -eq 0 ] && exit 0
  if [ $(( $(date +%s) + 1800 )) -gt "$END" ]; then
    echo "$(date +'%F %T') end time reached; $missing files still refused" >> "$LOG"; exit 3
  fi
  sleep 1800
done
