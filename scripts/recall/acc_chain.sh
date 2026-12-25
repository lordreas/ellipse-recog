#!/usr/bin/env bash
# Recall study: accumulated queries of the development sets with the recording, and the accumulated map views.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
rc accviews mxs --tag accv
rc accviews nclt --tag accv
for s in rt_short rt_glen nclt mxs; do rc acc $s --tag acc; done
echo chain done
