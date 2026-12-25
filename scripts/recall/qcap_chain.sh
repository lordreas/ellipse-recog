#!/usr/bin/env bash
# Recall study: query cap 4096 (all query triples of sparse scans) on the disk development sets, queries and map views.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
rc views rt_short --tag qcap4096 --set-opt query_cap=4096
rc views nclt --tag qcap4096 --set-opt query_cap=4096
for s in rt_glen mxs; do rc disk $s --tag qcap4096 --set-opt query_cap=4096; rc views $s --tag qcap4096 --set-opt query_cap=4096; done
echo chain done
