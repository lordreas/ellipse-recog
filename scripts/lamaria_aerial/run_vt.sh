#!/usr/bin/env bash
# Run a vote-over-time script with the memory limit: run_vt.sh <GB> <script.py> [args...]
cd "$(dirname "$0")"
gb="$1"; shift
exec /home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh "$gb" env -u PYTHONPATH PYTHONPATH=../../src:../lamaria:. \
  /home/leonard/git/ellipse-recog/.venv/bin/python -W ignore "$@"
