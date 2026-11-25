"""Processor time of the agreement test per query (brief "seq"): two earlier lists against the current one.

    env -u PYTHONPATH uv run python scripts/aerial/sq_timing.py [--N 100 300 1000]

Uses the stored tune lists (single images, 2,460 km2) and a fixed motion; one thread; the median of all queries.
"""
import argparse
import time

import numpy as np

from ellipse_recog.aerial import seqcheck as SC
from ellipse_recog.aerial.data import OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, nargs='+', default=[100, 300, 1000])
    ap.add_argument('--list', default='pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz')
    a = ap.parse_args()
    z = np.load(f'{OUT}/results/{a.list}')
    H, T, S = z['head'], z['t'][..., :2], z['score']
    for N in a.N:
        ms = []
        for q in range(30, len(H)):
            t0 = time.perf_counter()
            others = [(H[q - g, :N], T[q - g, :N], S[q - g, :N], 0.05, np.array([3.0, -140.0 * g / 14]))
                      for g in (14, 28)]
            sup, joint, part = SC.window_support(H[q, :N], T[q, :N], S[q, :N], others, 24.0, 8.0)
            ok = sup >= 3
            _ = int(np.flatnonzero(ok)[np.argmax(joint[ok])]) if ok.any() else -1
            ms.append((time.perf_counter() - t0) * 1e3)
        print(f'N {N}: agreement of one query with 2 earlier lists: median {np.median(ms):.2f} ms, '
              f'max {np.max(ms):.2f} ms ({len(ms)} queries)')


if __name__ == '__main__':
    main()
