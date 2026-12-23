#!/usr/bin/env bash
# Copy of the scan files of one data set from the lab NAS (read only, about 20 MB/s, 0.4-0.7 s per file in one
# stream) to the T9 under MC_CACHE/scans/<path below /mnt/ugnas/Datasets>, read by run_mc.py instead of the NAS file
# when it exists (same bytes). 8 parallel copies. Deleted after the data set is done (scripts/mapclosures only).
#   scripts/mapclosures/mirror.sh kitti|mulran|nclt|mulran_sejong [sequences ...]
set -uo pipefail
src=/mnt/ugnas/Datasets
dst="${MC_CACHE:-/media/leonard/T9/ellipse-recog/mapclosures}/scans"
what="$1"; shift
case "$what" in
  kitti) seqs=("${@:-00 02 05 06 08 07 09 13 15 16 18 03 04 10}"); dirs=(); for s in ${seqs[@]}; do dirs+=("kitti_odometry/dataset/sequences/$s/velodyne"); done ;;
  mulran) seqs=("${@:-Riverside01 Riverside03 DCC01 DCC02 DCC03 KAIST01 KAIST02 KAIST03 Riverside02}"); dirs=(); for s in ${seqs[@]}; do dirs+=("mulran/$s/Ouster"); done ;;
  mulran_sejong) dirs=("mulran/Sejong01/Ouster" "mulran/Sejong02/Ouster") ;;
  nclt) seqs=("${@:-2012-01-15 2012-05-26 2012-08-20 2012-02-04 2012-03-17 2012-06-15 2012-09-28 2012-11-16 2013-02-23}"); dirs=(); for s in ${seqs[@]}; do dirs+=("nclt/$s/velodyne_sync"); done ;;
  *) echo "usage"; exit 2 ;;
esac
for d in "${dirs[@]}"; do
  mkdir -p "$dst/$d"
  ( cd "$src/$d" && ls ) | while read -r f; do [ -s "$dst/$d/$f" ] || echo "$f"; done \
    | xargs -r -P 8 -I{} sh -c 'cp "$1/{}" "$2/{}.tmp" && mv "$2/{}.tmp" "$2/{}"' _ "$src/$d" "$dst/$d"
  echo "$(date '+%F %T') $d: $(ls "$dst/$d" | grep -vc tmp) files"
done
