"""Fix the spatial split of the flight ONCE, before the first engine run (refuses to overwrite).

The flight lines of AMtown01 run in one direction (a lawn-mower pattern). The split line is perpendicular to
them at the median along-track coordinate of the cruise images, so every flight line has a tune half and a
report half; queries within ``--margin`` m of the line belong to neither part (footprints of the two parts
do not overlap: an image covers about 135 m x 113 m).

    scripts/tools/mem_run.sh 2 env -u PYTHONPATH uv run python scripts/aerial/make_split.py
"""
from __future__ import annotations

import argparse
import datetime
import os

import numpy as np

from ellipse_recog.aerial.data import Frames

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--margin', type=float, default=75.0)
    a = ap.parse_args()
    path = f'{REPO}/configs/aerial/split.toml'
    if os.path.exists(path):
        raise SystemExit(f'{path} exists; the split is fixed')
    F = Frames()
    z = F.enu[:, 2]
    cruise = F.ok & (z > np.nanmax(z[F.ok]) - 5)
    v = np.diff(F.enu[cruise, :2], axis=0)
    v = v[np.linalg.norm(v, axis=1) > 0.2]
    # dominant direction of motion (sign-free): principal axis of the velocity vectors
    w, U = np.linalg.eigh(v.T @ v)
    d = U[:, -1]
    if d[0] < 0:
        d = -d
    u = F.enu[cruise, :2] @ d
    line = float(np.median(u))
    tune = (u < line - a.margin).sum()
    rep = (u > line + a.margin).sum()
    txt = (f'# Spatial split of AMtown01, fixed {datetime.date.today()} before the first engine run '
           f'(scripts/aerial/make_split.py).\n'
           f'# u = ax * east + ay * north (along the flight lines); tune: u < line - margin; report: u > line + margin.\n'
           f'# cruise images: tune {tune}, report {rep}, in the margin {cruise.sum() - tune - rep}\n'
           f'[split]\nax = {d[0]:.6f}\nay = {d[1]:.6f}\nline = {line:.2f}\nmargin = {a.margin:.1f}\n')
    open(path, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
