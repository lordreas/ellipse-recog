#!/usr/bin/env bash
# Out-of-map step at 1,000 km (the parts of the 1,000 km map without the own map): accumulated and single-scan query.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f run_tier.sh > /dev/null; do sleep 60; done
./job.sh acc_x1000 gpu accum_run.py run --step x1000 || echo "failed acc x1000"
./job.sh single_x1000 gpu accum_run.py run --step x1000 --single || echo "failed single x1000"
./job.sh keyed_est cpu keyed_est.py || echo "failed keyed_est"
echo x1000 done
