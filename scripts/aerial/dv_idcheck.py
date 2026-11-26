"""Identity check of ``dv_chain.py`` on the AMtown01 tune part (agent "devrun"): the files written by
``dv_chain.py all --seq AMtown01-tune`` (run id ``dvchk-tune-t12``) against the stored tune files of the frozen
pipeline. Every array and column must be equal (times and file names left out).

    env -u PYTHONPATH uv run python scripts/aerial/dv_idcheck.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

A = f'{DC.AER}/results'
PAIRS = [('pc-hyp1000-dvchk-tune-t12-g512-s0{c}-ordnfa.npz', 'pc-hyp1000-pc-tk2460-t12-g512-s0{c}-ordnfa.npz'),
         ('g2-stats-dvchk-tune-t12-s0{c}-rts.npz', 'g2-stats-tk2460-t12-s0{c}-rts.npz'),
         ('pc-hyp1000-g2-dvchk-tune-t12-s0{c}-rts.npz', 'pc-hyp1000-g2-tk2460-t12-s0{c}-rts.npz')]
SKIP = {'ms', 'list'}


def same(x, y):
    if x.dtype.kind in 'fc':
        return x.shape == y.shape and np.array_equal(x, y, equal_nan=True)
    return x.shape == y.shape and np.array_equal(x, y)


def main():
    bad = 0
    for c in ('', '-nim'):
        for mine, stored in PAIRS:
            zm, zs = np.load(f'{DC.RES}/{mine.format(c=c)}'), np.load(f'{A}/{stored.format(c=c)}')
            keys = sorted(set(zm.files) - SKIP)
            diff = [k for k in keys if k not in zs.files or not same(zm[k], zs[k])]
            miss = sorted(set(zs.files) - set(zm.files) - SKIP)
            bad += len(diff) + len(miss)
            print(f'{mine.format(c=c)}: {len(keys)} arrays, different {diff or "none"}, missing {miss or "none"}')
        for d in ('past', 'both'):
            m = pd.read_csv(f'{DC.RES}/ni-dvchk-tune-t12-s0-{d}{c}.csv')
            s = pd.read_csv(f'{A}/ni-tune-frozen-s0-{d}{c}.csv')
            cols = [k for k in s.columns if k in m.columns]
            diff = [k for k in cols if not (m[k].equals(s[k]) or np.allclose(m[k], s[k], equal_nan=True, rtol=0,
                                                                              atol=0))]
            bad += len(diff)
            acc = int(m.accepted.sum())
            print(f'ni-...-s0-{d}{c}: {len(m)} rows, {len(cols)} columns, different {diff or "none"}; accepted {acc}, '
                  f'found {int(m.found.sum())}, wrong {int(m.wrong_place.sum())}, one view {int(m.one_view.sum())}')
    print(f'RESULT: {bad} differences')


if __name__ == '__main__':
    main()
