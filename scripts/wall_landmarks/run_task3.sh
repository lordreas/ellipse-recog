#!/usr/bin/env bash
# Task 3 of docs/wall_landmarks.md: k13 with 10 km of distractor parts (the size bench's step 10), U and W.
set -euo pipefail
cd "$(dirname "$0")"
st="${STEP:-10}"
./job.sh "parts_k13_W_$st" gpu wl.py parts --qset k13 --m W --steps "$st"
for m in W U; do
  ./job.sh "run_k13_${m}_$st" gpu wl.py run --qset k13 --m "$m" --step "$st" --variants member=65536
done
echo "task3 $st done"
