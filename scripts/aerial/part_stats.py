"""Buildings of the map inside each query image (truth side) per part: explains differences between the parts.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/part_stats.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402


def main():
    F, M = Frames(), Mount.load()
    mp = MP.build_map('msb', 500)
    for part in ('tune', 'report'):
        fr = part_frames(F, part, Q.cached_frames())
        n = []
        for i in fr:
            R, t, s = F.true_similarity(int(i), M, 80.0)
            q = ((mp.x - t) @ R) / s
            n.append(int(((np.abs(q[:, 0]) < 60) & (np.abs(q[:, 1]) < 50)).sum()))
        n = np.array(n)
        print(f'{part}: {len(fr)} queries; footprint buildings per image median {np.median(n):.0f}, '
              f'images with 0 buildings {int((n == 0).sum())}, with < 5 {int((n < 5).sum())}, '
              f'height above ground median {np.median(F.agl[fr]):.0f} m')


if __name__ == '__main__':
    main()
