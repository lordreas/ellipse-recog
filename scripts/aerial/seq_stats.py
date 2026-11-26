"""Built-up share of the queries of prepared sequences: Microsoft building footprints whose centroid lies in the image
footprint at the true pose (AM area only: the footprints on disk cover +-60 km around AMtown). Truth side only.

    env -u PYTHONPATH uv run python scripts/aerial/seq_stats.py AMtown01 AMtown02 AMtown03 AMvalley01 ...
Output: data/datasets/mars_lvig/<seq>/buildings_per_query.csv and one line per sequence on stdout
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.aerial import buildings
from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import uavscenes as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    a = ap.parse_args()
    b = buildings.load()
    tree = cKDTree(b['centroid'])
    for seq in a.seqs:
        if U.area(seq) != 'AM':
            print(seq, 'no footprints on disk for this area')
            continue
        F = U.SeqFrames(seq)
        qs = F.queries()
        n = np.zeros(len(qs), int)
        for k, i in enumerate(qs):
            H = float(F.agl[i])
            hx, hy = 0.5 * C.W * H / C.F, 0.5 * C.H_IMG * H / C.F
            R, t, _ = F.true_similarity(int(i), None, H)
            near = tree.query_ball_point(t, np.hypot(hx, hy))
            if not near:
                continue
            q = (b['centroid'][near] - t) @ R              # into the query frame (x right, y up)
            n[k] = int(((np.abs(q[:, 0]) < hx) & (np.abs(q[:, 1]) < hy)).sum())
        os.makedirs(f'{U.DATA}/{seq}', exist_ok=True)
        np.savetxt(f'{U.DATA}/{seq}/buildings_per_query.csv', np.c_[qs, n], fmt='%d', delimiter=',',
                   header='frame,buildings', comments='')
        print(f'{seq}: {len(qs)} queries; buildings per image median {np.median(n):.0f}, mean {n.mean():.1f}; '
              f'none {int((n == 0).sum())}, fewer than 5 {int((n < 5).sum())}, 10 or more {int((n >= 10).sum())}')


if __name__ == '__main__':
    main()
