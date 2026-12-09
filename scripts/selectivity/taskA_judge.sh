#!/usr/bin/env bash
# Task A: the code designs judged with their own statistics, with those of the design without code, and with both.
cd "$(dirname "$0")"
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
export WORK_ROOT="$main/data/work"
py=(env -u PYTHONPATH "$main/.venv/bin/python" taskA.py judge)
"${py[@]}" --variant member=65536+ccap=256 --tag _s_v2 --null S1 --steps own,100,x100 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=256+code=24+ck --tag _s_v2 --null S0 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=256+code=24+ck --tag _s_v2 --null S1 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=256+code=24+ck --tag _s_v2 --null S0 --null2 S1 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=512 --tag _s_v2 --null S2 --steps own,100,x100 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=512+code=24+ck --tag _s_v2 --null S3 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=512+code=24+ck --tag _s_v2 --null S3 --null2 S2 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=2048+code=24+ck --tag _s_v2 --null S5 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=2048+code=24+ck --tag _s_v2 --null S5 --null2 S2 2>&1 | tail -n 1
echo "--- level 1e-4 for the code designs"
"${py[@]}" --variant member=65536+ccap=256+code=24+ck --tag _s_v2 --null S0 --level 4 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=512+code=24+ck --tag _s_v2 --null S3 --level 4 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=2048+code=24+ck --tag _s_v2 --null S5 --level 4 2>&1 | tail -n 1
"${py[@]}" --variant member=65536+ccap=256 --tag _s_v2 --null S1 --level 4 --steps own,100,x100 2>&1 | tail -n 1
