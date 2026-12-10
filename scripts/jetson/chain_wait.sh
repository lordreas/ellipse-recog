#!/usr/bin/env bash
# Wait for the Jetson (rule J8 of the brief): one ssh test every 10 minutes until the board answers or until the stop
# time. Exit 0 when it answers, 1 at the stop time. No network scan; the host entry of ~/.ssh/config only.
#   scripts/jetson/chain_wait.sh [stop "YYYY-MM-DD HH:MM"] [ssh options, e.g. -o HostName=<address>]
set -uo pipefail
stop=$(date -d "${1:-2026-12-11 03:00}" +%s); shift || true
log=/home/leonard/git/ellipse-recog/data/work/demos/jetson/chain/logs/wait.log
mkdir -p "$(dirname "$log")"
while :; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$@" jetson true 2>> "$log"; then
        echo "$(date '+%F %T') board answers" | tee -a "$log"
        exit 0
    fi
    echo "$(date '+%F %T') no answer" >> "$log"
    [ "$(date +%s)" -ge "$stop" ] && { echo "$(date '+%F %T') stop time reached" | tee -a "$log"; exit 1; }
    sleep 600
done
