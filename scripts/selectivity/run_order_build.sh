#!/usr/bin/env bash
# Ordered sub-cell layouts of every step (one job at a time).
set -uo pipefail
cd "$(dirname "$0")"
./job.sh order_build_k cpu sub_order.py build --qset k13 --steps own,10,30,100
./job.sh order_build_n cpu sub_order.py build --qset n0526 --steps own,10,30,100,m300
echo build done
