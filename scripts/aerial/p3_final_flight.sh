#!/usr/bin/env bash
# Part 3, frozen reference on the flight-area map: tune part, then the ONE report run (and the quad control).
set -uo pipefail
cd "$(dirname "$0")/../.."
PART=tune bash scripts/aerial/p3_final.sh flight
PART=report bash scripts/aerial/p3_final.sh flight
