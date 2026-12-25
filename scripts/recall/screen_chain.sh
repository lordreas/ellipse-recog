#!/usr/bin/env bash
# Recall study: screening of query-side options on the short road (statistics of the base map views for screening).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
rc disk rt_short --tag qcap4096 --set-opt query_cap=4096
rc disk rt_short --tag take12 --set-opt query_take=12 --set-opt query_cap=4096
rc disk nclt --tag qcap4096 --set-opt query_cap=4096
echo chain done
