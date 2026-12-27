#!/usr/bin/env bash
# First-guess sensitivity of repair A on the short road: k = 1 on one drive (check against the stored A file),
# then k = 0.5, 0.75, 1.5, 2 on the nine drives, three streams of 4 threads, each under a 6 GB memory limit.
set -uo pipefail
W="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
PY="env -u PYTHONPATH $M/.venv/bin/python"
LOG=/media/leonard/T9/ellipse-recog/acc_rule/logs
jobs=("1 2024-12-04-14-34")
for k in 0.5 2 0.75 1.5; do
  for q in 2024-12-04-14-34 2024-12-04-14-38 2024-12-04-14-44 2024-12-04-14-50 2024-12-04-14-59 \
           2024-12-04-15-04 2024-12-04-15-10 2024-12-04-15-19 2024-12-04-15-24; do jobs+=("$k $q"); done
done
printf '%s\n' "${jobs[@]}" | xargs -P 3 -L 1 bash -c \
  "$M/scripts/tools/mem_run.sh 6 $PY $W/scripts/acc_rule/odo_k.py --k \$0 --drive \$1 >> $LOG/odo_k.log 2>&1"
echo "odo chain done $(date)" >> $LOG/odo_k.log
