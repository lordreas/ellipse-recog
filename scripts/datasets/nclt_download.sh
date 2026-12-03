#!/usr/bin/env bash
# Download NCLT sessions of the BEVPlace++ protocol: LiDAR archive, ground truth, covariance, sensor data (IMU, GPS).
# Source: https://robots.engin.umich.edu/nclt/ (public S3 bucket of the authors, licence ODbL). Resumable (wget -c).
# Usage: nclt_download.sh <target_dir> [session ...]
set -euo pipefail
target=${1:?target dir}; shift
sessions=("$@")
if [ ${#sessions[@]} -eq 0 ]; then
  # BEVPlace++ (7), plus Scan Context / STD (2012-05-26, 2012-08-20, 2013-04-05) and RING++ (2012-08-20).
  sessions=(2012-01-15 2012-02-04 2012-03-17 2012-06-15 2012-09-28 2012-11-16 2013-02-23 2012-05-26 2012-08-20 2013-04-05)
fi
base=https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu
ua="dataset-client/1.0"
opts=(-nv -c --tries=10 --waitretry=30 --retry-connrefused -U "$ua")
mkdir -p "$target/velodyne_data" "$target/ground_truth" "$target/covariance" "$target/sensor_data"
for s in "${sessions[@]}"; do
  wget "${opts[@]}" -P "$target/ground_truth" "$base/ground_truth/groundtruth_$s.csv"
  wget "${opts[@]}" -P "$target/covariance" "$base/covariance/cov_$s.csv"
  wget "${opts[@]}" -P "$target/sensor_data" "$base/sensor_data/${s}_sen.tar.gz"
done
# LiDAR archives, two connections at a time.
printf '%s\n' "${sessions[@]}" | xargs -P 2 -I{} wget -nv -c --tries=10 --waitretry=30 --retry-connrefused -U "$ua" -P "$target/velodyne_data" "$base/velodyne_data/{}_vel.tar.gz"
echo done
