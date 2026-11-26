"""Thresholds of the descriptor test for the stored codes (agent "desc", ORACLE: the true pairs of D2 set them).

The D2 pairs of ``sp50r`` (raster map side) coded with the map PCA of ``ds_mapdesc.py`` (``pca_sp50_m32.npz``, the
codes of the stores): the cosine of the 8-bit codes for true and chance pairs (query at the nearest of R = 12 banks),
on the pairs that pass the direction test. For a chance share kept of 1/2 ... 1/64 the threshold and the share of
the true pairs it keeps. This is the only place where the truth sets a value of the method (a threshold, as the tail
rule of the decision is set on the control); it is set on the tune part, the part where every number of this study
is measured.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_thr.py
Output: desc/thr_sp50_m32.json and results/ds-thr.csv.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
from ds_mapdesc import PCA  # noqa: E402

KEEP = (2, 4, 8, 16, 32, 64)


def codes(x, P):
    c = np.clip(np.round(((x.astype(np.float64) - P['mu']) @ P['V']) * P['scale']), -127, 127)
    return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-12)


def main():
    P = {k: np.load(PCA)[k].astype(np.float64) for k in ('mu', 'V', 'scale')}
    rows, out = [], {}
    for ps in ('h5k', 'h12k'):
        z = np.load(f'{D.DESC}/d2/sp50r_{ps}.npz')
        mi = list(z['modes']).index('R12')
        T, C = z['T'], z['C']
        st = (codes(z['tq'][:, mi], P) * codes(z['tm'], P)).sum(1)
        sc = (codes(z['cq'][:, mi], P) * codes(z['cm'], P)).sum(1)
        for filt in ('dir', 'all'):
            mt = T[:, 4] > 0 if filt == 'dir' else np.ones(len(st), bool)
            mc = C[:, 4] > 0 if filt == 'dir' else np.ones(len(sc), bool)
            for k in KEEP:
                thr = float(np.quantile(sc[mc], 1 - 1 / k))
                r = dict(pset=ps, filter=filt, chance_keep=1 / k, thr=thr, true_kept=float(np.mean(st[mt] >= thr)),
                         n_true=int(mt.sum()), n_chance=int(mc.sum()))
                rows.append(r)
                if filt == 'dir':
                    out[f'{ps}/1/{k}'] = dict(thr=thr, true_kept=r['true_kept'], chance_keep=1 / k)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-thr.csv', index=False)
    json.dump(out, open(f'{D.DESC}/thr_sp50_m32.json', 'w'), indent=1)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
