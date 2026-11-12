"""Does the arrangement of different kinds resolve repetition? Found rate (best group at the labelled pose,
open acceptance) of queries with landmarks of several kinds against queries with one kind, at similar
numbers of landmarks.

    env -u PYTHONPATH uv run python scripts/vigor/g4_kinds_test.py results/<tag>__tune.csv --variant k2
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import data as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--variant', default='k2')
    a = ap.parse_args()
    for f in a.csv:
        d = pd.read_csv(f)
        d = d[d.in_map & (d.n >= 5)].copy()
        nk = []
        for pid in d['query']:
            z = np.load(D.CACHE / 'lm' / a.variant / f'{pid}.npz')
            k, c = np.unique(z['kind'], return_counts=True)
            nk.append(int((c >= 2).sum()))                      # kinds with at least 2 landmarks
        d['kinds'] = nk
        d['nbin'] = pd.cut(d.n, [4, 10, 20, 40, 200])
        t = d.groupby(['nbin', 'kinds'], observed=True).agg(queries=('found', 'size'), found=('found', 'sum'))
        t['rate'] = (t.found / t.queries).round(3)
        print(f)
        print(t.to_string())
        print(d.groupby('kinds').agg(queries=('found', 'size'), found=('found', 'sum'), n_median=('n', 'median')))


if __name__ == '__main__':
    main()
