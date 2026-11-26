#!/usr/bin/env bash
# Progress of the development runs (agent "devrun"): the last lines of every running log.
L=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}/demos/aerial_dev/logs
date
for f in "$L"/*.try*.log "$L"/lrcheck.log "$L"/lr_*.log "$L"/chain_*.log "$L"/batch.log "$L"/repeats.log; do
  [ -f "$f" ] || continue
  echo "-- $(basename "$f"): $(grep -c 's0: ' "$f") piece lines"
  tail -n "${N:-2}" "$f" | cut -c1-220
done
