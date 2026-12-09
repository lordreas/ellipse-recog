#!/usr/bin/env bash
# MulRan Sejong scans from the user's downloads (read only) to the T9 drive, same layout as DCC01 (Ouster/<stamp>.bin).
# Each archive is a tar.gz holding Ouster.tar; the sequence was found from the first scan stamp against
# ouster_front_stamp.csv: "Ouster-003 (3)" = Sejong01, "Ouster-002 (3)" = Sejong02, "Ouster-003 (2)" = Sejong03.
# A sequence is extracted only if at least 15 GB stay free on the T9 after it (30 GB estimated per sequence).
set -uo pipefail
dl=/home/leonard/Downloads
dst=/media/leonard/T9/ellipse-recog/datasets/mulran
log=/home/leonard/git/ellipse-recog/data/work/demos/baseline_scale/logs/sejong_extract.log
for pair in "Sejong01:Ouster-003 (3).tar.gz" "Sejong02:Ouster-002 (3).tar.gz" "Sejong03:Ouster-003 (2).tar.gz"; do
  s="${pair%%:*}"; f="${pair#*:}"
  free=$(df --output=avail -BG /media/leonard/T9 | tail -n 1 | tr -dc 0-9)
  if [ "$free" -lt 45 ]; then echo "$(date '+%F %T') $s not extracted: $free GB free on the T9 (needs about 30 + 15)" >> "$log"; continue; fi
  [ -d "$dst/$s/Ouster" ] && [ "$(ls "$dst/$s/Ouster" | wc -l)" -ge 27000 ] && { echo "$s exists" >> "$log"; continue; }
  mkdir -p "$dst/$s"
  gzip -dc "$dl/$f" | tar xOf - Ouster.tar | tar xf - -C "$dst/$s"
  echo "$(date '+%F %T') $s extracted: $(ls "$dst/$s/Ouster" | wc -l) scans, $(du -sh "$dst/$s/Ouster" | cut -f1); T9 free $(df -h --output=avail /media/leonard/T9 | tail -n 1)" >> "$log"
done
echo "end $(date)" >> "$log"
