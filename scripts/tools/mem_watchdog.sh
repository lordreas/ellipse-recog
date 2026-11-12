#!/usr/bin/env bash
# Safety net next to mem_run.sh: kills any process of this repository that grows above LIMIT_GB of
# resident memory, and logs the largest processes for diagnosis. On 2026-11-12 a single 52 GB job
# of an agent crashed the host session twice.
# Start (detached): setsid nohup scripts/tools/mem_watchdog.sh >/dev/null 2>&1 &
# Stop: pkill -f mem_watchdog.sh
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LIMIT_GB="${LIMIT_GB:-16}"
LOG="$REPO/data/work/demos/_status/mem.log"
n=0
while true; do
  while read -r pid rss comm; do
    [ "$rss" -gt $((LIMIT_GB * 1048576)) ] || continue
    cwd="$(readlink -f /proc/$pid/cwd 2>/dev/null || true)"
    cmd="$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-400)"
    case "$cwd $cmd" in
      *"$REPO"*) echo "$(date '+%F %T') KILL pid $pid rss $((rss / 1048576)) GB cwd $cwd cmd $cmd" >> "$LOG"; kill -9 "$pid" ;;
    esac
  done < <(ps -eo pid=,rss=,comm= --sort=-rss | head -5)
  n=$((n + 1))
  if [ $((n % 6)) -eq 0 ]; then
    { echo "$(date '+%F %T') free $(free -g | awk '/Mem:/{print $7}') GB; top:"; ps -eo rss=,pid=,args= --sort=-rss | head -3 | awk '{printf "   %.1f GB pid %s ", $1/1048576, $2; for(i=3;i<=NF&&i<14;i++) printf "%s ", $i; print ""}' | cut -c1-300; } >> "$LOG"
  fi
  sleep 5
done
