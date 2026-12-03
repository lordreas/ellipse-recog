#!/usr/bin/env bash
# Unpack the per-scan LiDAR files (velodyne_sync) and the sensor data of downloaded NCLT sessions.
# The raw packet file velodyne_hits.bin (about 70% of each archive) is not unpacked: the loaders read velodyne_sync.
# Stops when the free space on the drive falls below <min_free_gb>.
# Usage: nclt_unpack.sh <nclt_dir> <min_free_gb>
set -euo pipefail
root=${1:?nclt dir}; min_free=${2:?min free GB}
cd "$root"
for a in sensor_data/*_sen.tar.gz; do tar -xzf "$a"; done
for a in velodyne_data/*_vel.tar.gz; do
  s=$(basename "$a" _vel.tar.gz)
  free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$min_free" ]; then echo "stop: ${free} GB free"; exit 1; fi
  if [ -f "$s/velodyne_sync.done" ]; then continue; fi
  tar -xzf "$a" --exclude='*/velodyne_hits.bin'
  n=$(find "$s/velodyne_sync" -name '*.bin' | wc -l)
  echo "$n" > "$s/velodyne_sync.done"
  echo "$s $n scans $(du -sh "$s/velodyne_sync" | cut -f1)"
done
echo done
