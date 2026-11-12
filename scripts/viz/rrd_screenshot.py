"""Screenshots of a recording in a headless rerun viewer (to check a recording without a display).

  env -u PYTHONPATH uv run python scripts/viz/rrd_screenshot.py <file.rrd> <out_dir> [--steps 0 3 5] [--port 9917]

Writes <out_dir>/<stem>_q<step>.png for each step of the timeline ``query``.
"""
import argparse
import time
from pathlib import Path

from rerun.experimental import ViewerClient

ap = argparse.ArgumentParser()
ap.add_argument('rrd', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('--steps', type=int, nargs='*', default=[0])
ap.add_argument('--port', type=int, default=9917)
ap.add_argument('--wait', type=float, default=2.0)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
v = ViewerClient.spawn(headless=True, port=a.port, memory_limit='3GB', hide_welcome_screen=True)
try:
    time.sleep(2.0)
    v.open(str(a.rrd.resolve()))
    time.sleep(a.wait)
    for s in a.steps:
        v.set_time('query', sequence=s, play_state='paused')
        time.sleep(a.wait)
        p = a.out / f'{a.rrd.stem}_q{s}.png'
        v.save_screenshot(str(p.resolve()))
        print(p)
finally:
    v.quit()
