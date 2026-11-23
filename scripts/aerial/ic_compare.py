"""Image check: compare two score files of the same hypotheses (e.g. the GPU scorer against the CPU scorer).

    env -u PYTHONPATH uv run python scripts/aerial/ic_compare.py <scores A npz> <scores B npz> [--thr-from <ic json>]

Prints the largest and the 99th-percentile difference of the mean z and of every field's z and peak, and, with
--thr-from (the frozen thresholds of a json of ic_eval.py, mode 'all'), whether the accept decisions of the frozen rule
(best mean z among the first N above the threshold) are identical for every N of that json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def load(p):
    return np.load(p if os.path.isabs(p) else f'{RES}/{p}')


def decide(z, valid, N, thr):
    s = np.where(valid, z, -np.inf)
    out = []
    for k in range(len(s)):
        idx = np.flatnonzero(valid[k])[:N]
        if not len(idx):
            out.append((-1, False))
            continue
        j = idx[int(np.argmax(s[k, idx]))]
        out.append((int(j), bool(s[k, j] > thr)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--thr-from', default=None)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    Qn = min(len(A['frame']), len(B['frame']))
    N = min(A['z'].shape[1], B['z'].shape[1])
    assert np.array_equal(A['frame'][:Qn], B['frame'][:Qn])
    valid = (A['count'][:Qn, :N] >= 0)
    za, zb = A['z'][:Qn, :N].astype(float), B['z'][:Qn, :N].astype(float)
    ma, mb = za.mean(2), zb.mean(2)
    d = np.abs(ma - mb)[valid]
    print(f'{Qn} queries, {int(valid.sum())} hypotheses')
    print(f'mean z: largest difference {d.max():.4f}, 99th percentile {np.quantile(d, 0.99):.4f}, median {np.median(d):.5f}')
    for i, f in enumerate(('ngc', 'goc', 'gou')):
        dz = np.abs(za[..., i] - zb[..., i])[valid]
        dp = np.abs(A['peak'][:Qn, :N, i] - B['peak'][:Qn, :N, i])[valid]
        print(f'  {f}: z largest difference {dz.max():.4f}, peak largest difference {dp.max():.5f}')
    if a.thr_from:
        js = json.load(open(a.thr_from if os.path.isabs(a.thr_from) else f'{RES}/{a.thr_from}'))
        for n in sorted(js['N'], key=int):
            if int(n) > N:
                continue
            thr = float(js['N'][n]['thr_all'])
            da, db = decide(ma, valid, int(n), thr), decide(mb, valid, int(n), thr)
            same_acc = sum(x[1] == y[1] for x, y in zip(da, db))
            same_all = sum(x == y for x, y in zip(da, db))
            print(f'N = {n} (threshold {thr:.3f}): accept decision identical in {same_acc} of {Qn} queries; '
                  f'decision and chosen hypothesis identical in {same_all}; accepted A {sum(x[1] for x in da)}, '
                  f'B {sum(x[1] for x in db)}')


if __name__ == '__main__':
    main()
