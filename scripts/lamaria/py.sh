#!/bin/bash
# Python of the LaMAria scripts. In a checkout with its own environment: env -u PYTHONPATH uv run python. In a git
# worktree without one (agent work): the environment of the main checkout (MAIN_CHECKOUT) with this checkout's src
# first on the path, so that the code of this checkout runs.
# Usage: scripts/lamaria/py.sh <script.py> [args...]
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}
export WORK_ROOT=${WORK_ROOT:-$MAIN/data/work}
if [ -d "$REPO/.venv" ]; then
  cd "$REPO" && exec env -u PYTHONPATH uv run python "$@"
fi
exec env -u PYTHONPATH PYTHONPATH="$REPO/src" MAIN_CHECKOUT="$MAIN" "$MAIN/.venv/bin/python" "$@"
