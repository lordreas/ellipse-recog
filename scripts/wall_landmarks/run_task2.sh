#!/usr/bin/env bash
# Task 2 of docs/wall_landmarks.md on one size-bench query set (QS=k13|n0526): landmark caches, own maps, runs of U
# and W against the own map and the control queries. One job at a time.
set -euo pipefail
cd "$(dirname "$0")"
qs="${QS:-k13}"
for m in ${MS:-W U}; do
  ./job.sh "prep_${qs}_$m" gpu wl.py prep --qset "$qs" --m "$m"
  [ "$m" = U ] || ./job.sh "maps_${qs}_$m" gpu wl.py maps --qset "$qs" --m "$m"
  if [ "$qs" = n0526 ] && [ "$m" != U ]; then          # the control map of n0526 is the k13 map of the method
    ./job.sh "maps_k13_$m" gpu wl.py maps --qset k13 --m "$m"
  fi
  ./job.sh "run_${qs}_${m}_own" gpu wl.py run --qset "$qs" --m "$m" --step own --variants member=65536
  ./job.sh "run_${qs}_${m}_ctl" gpu wl.py run --qset "$qs" --m "$m" --step ctl --variants member=65536
done
echo "task2 $qs done"
