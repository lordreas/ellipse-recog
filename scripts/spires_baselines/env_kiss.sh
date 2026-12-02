#!/usr/bin/env bash
# Separate environment for KISS-Matcher (Lim et al., ICRA 2025; MIT-SPARK/KISS-Matcher, MIT): the released Python
# package from PyPI. Nothing of the repository environment is changed.
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
env="$main/data/work/demos/spires_baselines/env/kiss"
[ -x "$env/bin/python" ] || uv venv -q -p 3.11 "$env"
VIRTUAL_ENV="$env" uv pip install -q kiss-matcher "numpy<2" scipy pandas pyyaml
VIRTUAL_ENV="$env" uv pip show kiss-matcher | head -n 12
"$env/bin/python" -I -c "import kiss_matcher as k; print([n for n in dir(k) if not n.startswith('_')])"
