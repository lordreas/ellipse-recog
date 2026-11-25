#!/usr/bin/env bash
# The processes on the GPU now (memory, command), for the record of a timing run (agent "key").
date
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read -r pid mem; do
  echo "$pid,$mem, $(ps -o args= -p "$pid" | cut -c1-120)"
done
