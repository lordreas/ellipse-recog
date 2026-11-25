"""The dense corner set of the whole map box as one file for the second geometric check (agent geo2): position,
edge direction and corner strength of every corner of the count set (the chunk files that ``piece_count_set``
reads; no tile is read).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/g2_mapcache.py [--half 24800]
"""
from __future__ import annotations

import argparse
import os

from ellipse_recog.aerial.check2 import build_count_set
from ellipse_recog.aerial.data import OUT

CACHE = f'{OUT}/cache/g2'


def path_for(det: str, half: float) -> str:
    return f'{CACHE}/countset_{det}_h{int(half)}.npz'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', default='harris05_d12k_ow4')
    ap.add_argument('--half', type=float, default=24800.0)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    build_count_set(a.det, a.half, path_for(a.det, a.half), threads=a.threads)


if __name__ == '__main__':
    main()
