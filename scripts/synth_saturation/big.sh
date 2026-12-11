#!/usr/bin/env bash
# One large-memory job of the saturation study (docs/synth_saturation.md): under the exclusive GPU lock, with at most
# HOST GB of host memory (mem_run.sh) and GPU GB of GPU memory. After the lock is taken, both limits are lowered to what
# is free less 4 GB (host) and 1 GB (GPU). The command gets the GPU limit as its last argument pair (--gpu-gb G).
#   big.sh HOST GPU command...
set -euo pipefail
host=$1 gpu=$2
shift 2
exec /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh exclusive bash -c '
  host=$1 gpu=$2
  shift 2
  avail=$(free -g | awk "/^Mem:/{print \$7}")
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk "{s += \$1} END {print int(s / 1024)}")
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk "{print int(\$1 / 1024)}")
  h=$(( avail - 4 < host ? avail - 4 : host ))
  g=$(( total - used - 1 < gpu ? total - used - 1 : gpu ))
  echo "big job $(date "+%F %T"): host limit $h GB (available $avail), GPU limit $g GB (other processes $used GB)" >&2
  exec /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh "$h" "$@" --gpu-gb "$g"
' _ "$host" "$gpu" "$@"
