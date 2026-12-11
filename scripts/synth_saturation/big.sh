#!/usr/bin/env bash
# One large-memory job of the saturation study (docs/synth_saturation.md): under the exclusive GPU lock, with HOST GB of
# host memory (mem_run.sh) and GPU GB of GPU memory. After the lock is taken, the job starts only if that much is free
# (host: available less 4 GB; GPU: total less the other processes less 1 GB) and HOST stays below the 16 GB process
# limit of the machine (scripts/tools/mem_watchdog.sh); else it stops with a line "STOP ..." and exit code 3. The
# command gets the GPU limit as its last argument pair (--gpu-gb G).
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
  if [ "$host" -ge 16 ]; then
    echo "STOP $(date "+%F %T"): the job needs $host GB of host memory; the watchdog stops processes above 16 GB" >&2
    exit 3
  fi
  if [ $((avail - 4)) -lt "$host" ] || [ $((total - used - 1)) -lt "$gpu" ]; then
    echo "STOP $(date "+%F %T"): needs host $host GB (available $avail less 4), GPU $gpu GB (free $((total - used)) less 1)" >&2
    exit 3
  fi
  echo "big job $(date "+%F %T"): host limit $host GB (available $avail), GPU limit $gpu GB (other processes $used GB)" >&2
  exec /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh "$host" "$@" --gpu-gb "$gpu"
' _ "$host" "$gpu" "$@"
