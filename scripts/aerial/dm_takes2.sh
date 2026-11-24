#!/usr/bin/env bash
# Dims study, second chain of the constructions (after the memory fix): triples and pairs for every take, 4-tuples
# for map take 12 without cap. bash scripts/aerial/dm_takes2.sh true|chance
set -u
cd "$(cd "$(dirname "$0")/../.." && pwd)"
if [ "$1" = true ]; then
  CAP=0 QMS="16:16 6:6" bash scripts/aerial/dm_takes.sh true
else
  FAMS="k3 k2" CAP=1024 QMS="8:12 8:16" bash scripts/aerial/dm_takes.sh chance
  FAMS="k3 k2" CAP=0 QMS="8:12 12:12 16:16 6:6" bash scripts/aerial/dm_takes.sh chance
  TAGSUF=k4 FAMS="k4" CAP=0 QMS="8:12" bash scripts/aerial/dm_takes.sh chance
fi
