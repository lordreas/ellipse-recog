"""The dense corner set of the whole map box as one file for the second geometric check (agent geo2) and the
descriptor count: position, edge direction and corner strength of every corner of the count set (the chunk files that
``piece_count_set`` reads; no tile is read).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/g2_mapcache.py [--half 24800]
    ... g2_mapcache.py --area vpair                  # fixed box of the map (aerial/mapdef.py)
Output: <map g2 folder>/countset_<det>_<h<half>|box>.npz (AMtown: data/work/demos/aerial/cache/g2/).
"""
from __future__ import annotations

import argparse
import os

from ellipse_recog.aerial import mapdef as MD
from ellipse_recog.aerial.check2 import build_count_set
from ellipse_recog.aerial.data import OUT

CACHE = f'{OUT}/cache/g2'


def path_for(det: str, half: float | None, area=None) -> str:
    md = MD.get(area)
    return f'{md.g2}/countset_{det}_{md.tag(half)}.npz'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='amtown', help='map definition: ' + ', '.join(MD.MAPS))
    ap.add_argument('--det', default='harris05_d12k_ow4')
    ap.add_argument('--half', type=float, default=None, help='half width (m); AMtown default 24800; none: fixed box')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    md = MD.get(a.area)
    if a.half is None and md.box is None:
        if not md.is_amtown:
            raise SystemExit(f'map {md.name}: give --half (no fixed box)')
        a.half = 24800.0
    os.makedirs(md.g2, exist_ok=True)
    build_count_set(a.det, a.half, path_for(a.det, a.half, md), threads=a.threads, area=md)


if __name__ == '__main__':
    main()
