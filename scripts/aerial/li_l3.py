"""L3: sequential log-odds verification (the form of Astrometry.net) as the one-view score (agent "litideas",
docs/sat_litideas.md; tune part only).

Input: the statistics of the second check (``g2_check.py``, ``results/g2-stats-<name>.npz``): the refined pose of
each of the best 300 hypotheses (the pose of score2 = ``lsd``). For each hypothesis and each query corner, in the
order of corner strength (strongest first): matched or not (a map corner within ``--r`` m whose edge direction
agrees within ``--tol`` deg), and the chance of a match at that place, p = (1 - exp(-rho pi r^2)) f with the local map
density rho (20 m, as ``check2``) and the local direction share f (``check2.DirDensity``). This script stores these
two vectors per hypothesis; ``li_l3_eval.py`` turns them into log odds (a matched corner adds log((q + (1 - q) p) /
p), an unmatched corner log(1 - q); q = the chance that a corner is found again at the true place), the sequential
test with accept and reject bounds, and the decisions. No truth here.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/li_l3.py --stats tk2460-t12-s0-rts
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

import li_common as LC
import li_qcache as QC
from ellipse_recog.aerial import check2 as C2

_G = {}


def one(q, qd, cmap, h, t, s, r, tol, margin=24.0, dens_r=20.0):
    from scipy.spatial import cKDTree
    p = C2.place(q, h, t, s)
    idx = cmap.crop(p.min(0) - margin, p.max(0) + margin)
    mx, md = cmap.x[idx], cmap.d[idx]
    n = len(q)
    if len(mx) < 3:
        return np.zeros(n, bool), np.full(n, 1e-3)
    tree = cKDTree(mx)
    qdm = qd + h
    nb = tree.query_ball_point(p, r)
    matched = np.fromiter(((len(js) > 0) and bool((np.abs(C2.wrap(qdm[i] - md[js])) <= tol).any())
                           for i, js in enumerate(nb)), bool, n)
    rho = tree.query_ball_point(p, dens_r, return_length=True) / (math.pi * dens_r ** 2)
    rho = np.maximum(rho, 500e-6)                     # floor of check2 (500 per km2)
    f = C2.DirDensity(md).share(qdm, tol)
    pb = (1 - np.exp(-rho * math.pi * r * r)) * f
    return matched, np.clip(pb, 1e-4, 0.999)


def work(qi):
    z, Qs, cmap, P = _G['z'], _G['Qs'], _G['cmap'], _G['P']
    q, qd, qs = Qs[qi]
    o = np.argsort(-qs, kind='stable')               # strongest first
    q, qd = q[o], qd[o]
    N = z['tx'].shape[1]
    M = np.zeros((N, len(q)), bool)
    PB = np.full((N, len(q)), np.nan, np.float32)
    ms = np.full(N, np.nan)
    for k in range(N):
        if not (np.isfinite(z['c2'][qi, k]) and np.isfinite(z['head'][qi, k])):
            continue
        t0 = time.perf_counter()
        M[k], PB[k] = one(q, qd, cmap, float(z['head'][qi, k]), np.array([z['tx'][qi, k], z['ty'][qi, k]]),
                          float(z['scale'][qi, k]), P['r'], math.radians(P['tol']))
        ms[k] = 1e3 * (time.perf_counter() - t0)
    return qi, M, PB, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stats', required=True, help='g2-stats-<name>.npz (refined poses)')
    ap.add_argument('--r', type=float, default=2.0)
    ap.add_argument('--tol', type=float, default=10.0)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    z = dict(np.load(f'{LC.RES}/g2-stats-{a.stats}.npz'))
    fr, Qs = QC.load(int(z['strip']))
    assert np.array_equal(z['frame'], fr)
    cmap = C2.CornerMap.load(LC.MAPFILE)
    P = dict(r=a.r, tol=a.tol)
    _G.update(z=z, Qs=Qs, cmap=cmap, P=P)
    t1 = time.time()
    res = {}
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n_done, (qi, M, PB, ms) in enumerate(pool.imap_unordered(work, range(len(fr)), chunksize=1)):
            res[qi] = (M, PB, ms)
            if n_done % 20 == 0:
                print(f'query {n_done + 1}/{len(fr)}, {time.time() - t1:.0f} s', flush=True)
    n = np.array([res[i][0].shape[1] for i in range(len(fr))])
    off = np.r_[0, np.cumsum(n)]
    N = z['tx'].shape[1]
    path = f'{LC.CACHE}/l3-{a.stats}-r{a.r:g}.npz'
    np.savez(path + '.tmp.npz', frame=fr, stats=a.stats, N=N, n=n, off=off, prm=repr(P),
             matched=np.concatenate([res[i][0] for i in range(len(fr))], axis=1),
             pb=np.concatenate([res[i][1] for i in range(len(fr))], axis=1),
             ms=np.stack([res[i][2] for i in range(len(fr))]))
    os.replace(path + '.tmp.npz', path)
    ms = np.concatenate([res[i][2] for i in range(len(fr))])
    print(f'wrote {path}; {np.nanmedian(ms):.2f} ms per hypothesis (median, one worker), wall {time.time() - t1:.0f} s',
          flush=True)


if __name__ == '__main__':
    main()
