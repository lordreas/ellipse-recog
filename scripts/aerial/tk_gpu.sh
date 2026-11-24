#!/usr/bin/env bash
# GPU memory of my k-tuple processes (brief "tuples"; the lead's total limit 9 GB over all of them).
#   bash scripts/aerial/tk_gpu.sh            -> one line per tk_run process and the total in MiB
set -uo pipefail
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
total=0
for p in $(pgrep -f "python3 scripts/aerial/tk_run.py"); do
  m=$(echo "$apps" | awk -F', ' -v p="$p" '$1 == p {print $2}')
  m=${m:-0}
  total=$((total + m))
  echo "$p ${m} MiB $(ps -o args= -p "$p" | grep -o -- '--tag [^ ]*')"
done
echo "total ${total} MiB"
