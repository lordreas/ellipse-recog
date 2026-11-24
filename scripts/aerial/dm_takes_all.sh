#!/usr/bin/env bash
# All constructions of the equal-chance question, one pass kind: bash scripts/aerial/dm_takes_all.sh true|chance
set -u
cd "$(cd "$(dirname "$0")/../.." && pwd)"
CAP=1024 QMS="8:8 8:12 8:16" bash scripts/aerial/dm_takes.sh "$1"
CAP=0 QMS="8:8 12:12 8:12 16:16" bash scripts/aerial/dm_takes.sh "$1"
