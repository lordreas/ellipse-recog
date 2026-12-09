"""Robustness, candidate (a), estimate before building: a key inside the sub-cell (the quota of 256 per (sub-cell, key)).
Two numbers per key (docs/scale_robust.md section 2a):
- survival: the mean chance that an entry of the own map (a potential right entry) is kept, min(1, 256 / n), with n the
  entries of its sub-cell (no key) or of its (sub-cell, key) group, on the n0526 100 km map (plain sub-cell layout);
- agreement (ORACLE): the share of the true query-map triple pairs of section 2 (NCLT set) whose keys agree.
Keys: ordered landmark types (8 values); one bit per landmark from the shape code, rotation free (occupied cells of the
code at least the median count; 8 values); both (64 values).

  keyed_est.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import attrs as A  # noqa: E402,I001

sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
import bench as B  # noqa: E402

from ellipse_recog.gpu.mapload import npz_mmap  # noqa: E402

LAY = B.OUT / 'maps' / 'demos' / 'boreas' / 'engine' / 'ours_u_nclt0204_all_100-map-cfce6e24.layout-sub-r0.8.npz'
LM = B.OUT / 'maps' / 'link' / 'ours_u_nclt0204_all_100' / 'map' / 'landmarks.npz'
CODES = C.OUT / 'bench_codes_v2' / 'n0526_100.npz'


def main():
    z = np.load(LAY, allow_pickle=False)
    ss = np.asarray(z['substart'], np.int64)
    mt = npz_mmap(LAY, ('mtup',))['mtup']
    tag = np.asarray(np.load(LM)['tag'], np.int64)
    code = np.load(CODES)['code']
    pop = A.popcount(code)
    thr = int(np.median(pop[pop > 0]))
    bit = (pop >= thr).astype(np.int64)
    n_own = int(np.load(C.OUT / 'bench_codes' / 'n0526_own.npz')['code'].shape[0])
    M = int(z['M'])
    keys = {'type': lambda t: (tag[t] * [4, 2, 1]).sum(1), 'code bit': lambda t: (bit[t] * [4, 2, 1]).sum(1),
            'type + code bit': lambda t: (tag[t] * [4, 2, 1]).sum(1) * 8 + (bit[t] * [4, 2, 1]).sum(1)}
    acc = {k: [0.0, 0.0, 0] for k in ['none'] + list(keys)}
    chunk = 1 << 24
    a = 0
    while a < M:
        b = int(ss[np.searchsorted(ss, min(a + chunk, M), 'right') - 1])
        if b <= a:
            b = int(ss[np.searchsorted(ss, a, 'right')])
        t = np.asarray(mt[a:b], np.int64)
        i0 = np.searchsorted(ss, a, 'right') - 1
        bounds = ss[i0:np.searchsorted(ss, b, 'left') + 1]
        sid = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
        own = (t < n_own).all(1)
        n = np.diff(bounds)[sid]
        acc['none'][0] += np.minimum(1.0, 256.0 / n[own]).sum()
        acc['none'][2] += int(own.sum())
        for k, f in keys.items():
            kv = f(t)
            g = sid * 64 + kv
            u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
            acc[k][0] += np.minimum(1.0, 256.0 / cnt[inv][own]).sum()
            acc[k][2] += int(own.sum())
        a = b
    # agreement on the true pairs of section 2 (NCLT, ORACLE)
    Q = dict(np.load(C.OUT / 'pairs' / 'nclt_queries.npz'))
    Mp = dict(np.load(C.OUT / 'pairs' / 'nclt_map.npz'))
    K = dict(np.load(C.OUT / 'pairs' / 'nclt_cands.npz'))
    tr = K['true']
    q, m = K['q'][tr].astype(np.int64), K['m'][tr].astype(np.int64)
    qpop = A.popcount(Q['code_banks'][:, 0])
    mpop = A.popcount(Mp['code'])
    qb, mb = (qpop >= thr).astype(np.int64), (mpop >= thr).astype(np.int64)
    agree = {'type': (Q['tag'][q] == Mp['tag'][m]).all(1).mean(),
             'code bit': (qb[q] == mb[m]).all(1).mean()}
    agree['type + code bit'] = ((Q['tag'][q] == Mp['tag'][m]) & (qb[q] == mb[m])).all(1).mean()
    print(f'code bit threshold: {thr} occupied cells of 32')
    print('| key | values | mean survival of own-map entries at 100 km | gain against no key | true pairs that agree '
          '(ORACLE, NCLT) | expected right entries kept, relative to no key |')
    print('|---|---|---|---|---|---|')
    base = acc['none'][0] / acc['none'][2]
    print(f'| none | 1 | {base:.3f} | 1.00 | 1.000 | 1.00 |')
    for k, vals in (('type', 8), ('code bit', 8), ('type + code bit', 64)):
        s = acc[k][0] / acc[k][2]
        print(f'| {k} | {vals} | {s:.3f} | {s / base:.2f} | {agree[k]:.3f} | {s / base * agree[k]:.2f} |')


if __name__ == '__main__':
    main()
