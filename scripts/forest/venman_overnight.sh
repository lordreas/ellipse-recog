#!/usr/bin/env bash
# Overnight chain: the retry loop (1 GB memory limit) and, if it got all files, the 12 Venman pairs.
cd "$(dirname "$0")/../.."
scripts/tools/mem_run.sh 1 bash scripts/forest/venman_fetch.sh
rc=$?
echo "$(date +'%F %T') fetch exit $rc" >> data/work/demos/forest/logs/venman_fetch.log
[ $rc -eq 0 ] && scripts/forest/venman_run.sh
echo "$(date +'%F %T') overnight chain done" >> data/work/demos/forest/logs/venman_fetch.log
