#!/usr/bin/env bash
# One large-memory job of the saturation study (docs/synth_saturation.md): under the exclusive GPU lock, with HOST GB of
# host memory (mem_run.sh) and GPU GB of GPU memory. Rules of the machine: a process above the watchdog limit is killed
# (scripts/tools/mem_watchdog.sh, 24 GB), so HOST may be at most 23 GB; a job above 10 GB starts only when at least
# max(28, HOST + 4) GB are available. Before it takes the lock the job waits (checks every 2 minutes, at most 4 hours)
# until that memory is available; after the lock is taken it checks host and GPU memory once more and stops with a line
# "STOP ..." and exit code 3 when either is short (it never starts with a limit below its need). The command gets the
# GPU limit as its last argument pair (--gpu-gb G).
#   big.sh HOST GPU command...
set -euo pipefail
host=$1 gpu=$2
shift 2
if [ "$host" -gt 23 ]; then
  echo "STOP $(date '+%F %T'): the job needs $host GB of host memory; the watchdog stops processes above 24 GB" >&2
  exit 3
fi
need=10
if [ "$host" -gt 10 ]; then need=$(( host + 4 > 28 ? host + 4 : 28 )); fi
for i in $(seq 0 120); do
  avail=$(free -g | awk '/^Mem:/{print $7}')
  [ "$avail" -ge "$need" ] && break
  if [ "$i" -eq 120 ]; then
    echo "STOP $(date '+%F %T'): $avail GB available after 4 hours of waiting, the job needs $need GB" >&2
    exit 3
  fi
  [ $((i % 15)) -eq 0 ] && echo "wait $(date '+%F %T'): $avail GB available, the job needs $need GB" >&2
  sleep 120
done
exec /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh exclusive bash -c '
  host=$1 gpu=$2 need=$3
  shift 3
  avail=$(free -g | awk "/^Mem:/{print \$7}")
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk "{s += \$1} END {print int(s / 1024)}")
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk "{print int(\$1 / 1024)}")
  if [ "$avail" -lt "$need" ] || [ $((total - used - 1)) -lt "$gpu" ]; then
    echo "STOP $(date "+%F %T"): needs host $host GB (available $avail, start rule $need), GPU $gpu GB (free $((total - used)) less 1)" >&2
    exit 3
  fi
  echo "big job $(date "+%F %T"): host limit $host GB (available $avail), GPU limit $gpu GB (other processes $used GB)" >&2
  exec /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh "$host" "$@" --gpu-gb "$gpu"
' _ "$host" "$gpu" "$need" "$@"
