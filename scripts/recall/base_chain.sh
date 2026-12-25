#!/usr/bin/env bash
# Recall study: the development queries of the final single-scan design with all 50 hypotheses recorded.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
for s in nclt rt_short rt_glen mxs; do rc disk $s --tag base; done
for s in mxs nclt rt_short rt_glen; do rc views $s --tag base; done
for q in 03 04 07 09 10 13 15 16 18; do rc lc kitti $q --tag base; done
rc lc mulran Riverside03 --tag base
echo chain done
