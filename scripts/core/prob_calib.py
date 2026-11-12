"""Calibration of the covariance gate on the Boreas validation split (item L2, M2).

Per in-map validation query (sets A B B2 C D; ground truth used only to label true pairs):

1. query objects moved by the true pose; a query object's true partner is the mutual nearest map object
   within 1 m. Residuals against the predicted sigma: query object sigma(range in its own scan) from
   ``prob_sigma_range.py``, map object sigma of its merged observations;
2. true tuple pairs: a query tuple variant (ordered as for the lookup) whose 4 objects have partners that
   form a map tuple in the same order. For them: share inside the 95% gate of S_q + S_m (6 dof), share
   inside the 0.8 m ball;
3. candidates per probe (all query variants): map tuples inside the 0.8 m ball, inside the covariance gate,
   and inside the reach ball of the gate (``lookup_reach``).

``--inflate`` multiplies every sigma (query and map) by the factors given; the tables list each one.

Usage: env -u PYTHONPATH uv run python scripts/core/prob_calib.py [--limit 20] [--inflate 1 1.25 1.5]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from prob_common import IN_MAP, OUT, load_method, load_queries, load_state, query_objects, sigma_model
from ellipse_recog.core import uncertainty as U
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.gpu.torch_ops import DEV, ORD, HashGrid, variants

Q95_6 = U.chi2_quantile(0.95, 6)
Q95_3 = U.chi2_quantile(0.95, 3)


def map_tuple_cov(m, sig_map):
    """S (T, 6, 6) float32 of every map tuple (isotropic map object sigma), and its largest eigenvalue."""
    tup = torch.as_tensor(m.index.tuples, device=DEV).long()
    xy = torch.as_tensor(m.index.xy, device=DEV, dtype=torch.float64)
    var = torch.as_tensor(sig_map, device=DEV, dtype=torch.float64) ** 2
    out = torch.empty((len(tup), 6, 6), dtype=torch.float32, device=DEV)
    lam = torch.empty(len(tup), dtype=torch.float64, device=DEV)
    for a in range(0, len(tup), 262_144):
        t = tup[a:a + 262_144]
        S = U.tuple_covariance(xy[t], var[t], 0.0, 'frame')
        out[a:a + 262_144] = S.float()
        lam[a:a + 262_144] = U.max_eigenvalue(S)
    return out, lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--inflate', type=float, nargs='*', default=[1.0, 1.25, 1.5, 2.0])
    ap.add_argument('--grid', type=float, default=1.2, help='radius of the candidate grid for the gate counts')
    ap.add_argument('--name', default='calib')
    ap.add_argument('--chunk', type=int, default=32, help='probes per grid lookup (GPU memory)')
    a = ap.parse_args()
    m = load_method()
    sa, sb, sig_map = sigma_model()
    cfg = m.cfg
    t0 = time.perf_counter()
    Sm_all, lam_m = map_tuple_cov(m, sig_map)
    print(f'map tuple covariances in {time.perf_counter() - t0:.1f} s; lambda_max sqrt: median {lam_m.sqrt().median():.3f}, '
          f'99% {lam_m.sqrt().quantile(0.99):.3f}, 99.9% {lam_m.sqrt().quantile(0.999):.3f}, max {lam_m.sqrt().max():.3f}', flush=True)
    map_var_max = float(lam_m.quantile(0.999))
    hashes = torch.as_tensor(m.index.hashes, device=DEV, dtype=torch.float64)
    grid08 = m.engine.grid                                             # radius 0.8 (the method's)
    gridG = HashGrid(m.index.hashes, a.grid)
    lut = {tuple(r): i for i, r in enumerate(m.index.tuples.tolist())}
    tree = cKDTree(m.index.xy)
    ref = load_queries(IN_MAP, a.limit)
    print(f'{len(ref)} in-map validation queries; {load_state()}', flush=True)
    obj_rows, pair_rows, probe_rows = [], [], []
    infl = np.asarray(a.inflate)
    for k, r in enumerate(ref.itertuples()):
        x = query_objects(m, r.uid)
        if x is None or len(x) < 8:
            continue
        gt = np.asarray(r.gt).reshape(4, 4)
        p = x @ gt[:3, :3].T + gt[:3, 3]
        d, j = tree.query(p, distance_upper_bound=1.0)
        back = cKDTree(p).query(m.index.xy[np.minimum(j, len(m.index.xy) - 1)])[1]
        corr = np.where(np.isfinite(d) & (back == np.arange(len(p))), j, -1)
        rng_q = np.linalg.norm(x, axis=1)
        sq = U.lidar_sigma(rng_q, sa, sb)
        has = corr >= 0
        e = p[has] - m.index.xy[corr[has]]
        s2 = sq[has] ** 2 + sig_map[corr[has]] ** 2
        obj_rows.append(dict(set=r.set, n=len(x), rng=rng_q[has], e2=(e ** 2).sum(1), s2=s2, ez=e[:, 2]))
        # query tuple variants, as in the lookup
        pool = m.pool(x, None, m.desc, cfg, 'geometry')
        if not len(pool):
            continue
        xq = torch.as_tensor(x, device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        h, ti, oi = variants(xq[pl], cfg.noise)
        qv = pl[ti].gather(1, ORD[oi])                                 # (V, 4) ordered query objects
        varq = torch.as_tensor(sq, device=DEV) ** 2
        Sq = U.tuple_covariance(xq[qv], varq[qv], 0.0, 'frame')
        # true pairs
        qvn = qv.cpu().numpy()
        mid = corr[qvn]
        okv = (mid >= 0).all(1)
        rows = np.array([lut.get(tuple(t), -1) if o else -1 for t, o in zip(mid.tolist(), okv)])
        tp = np.flatnonzero(rows >= 0)
        if len(tp):
            tpt = torch.as_tensor(tp, device=DEV)
            mr = torch.as_tensor(rows[tp], device=DEV)
            diff = hashes[mr] - h[tpt]
            Sp = Sq[tpt] + Sm_all[mr].double()
            d2, logdet = U.mahalanobis(diff, Sp)
            pair_rows.append(dict(set=r.set, d2=d2.cpu().numpy(), e=diff.norm(dim=1).cpu().numpy(),
                                  lam_q=U.max_eigenvalue(Sq[tpt]).cpu().numpy(), span=h[tpt, 0].cpu().numpy()))
        # candidates per probe: 0.8 ball, gate (and its reach ball) within the grid radius
        reach = U.lookup_reach(Sq, EngineConfig(gate='covariance', extra={'map_var_max': map_var_max}))
        n08 = torch.zeros(len(h), dtype=torch.long, device=DEV)
        ng = torch.zeros((len(infl), len(h)), dtype=torch.long, device=DEV)
        nr = torch.zeros(len(h), dtype=torch.long, device=DEV)
        for c in range(0, len(h), a.chunk):
            qr, mr_ = grid08.query(h[c:c + a.chunk].float())
            n08 += torch.bincount(qr + c, minlength=len(h))
            qr, mr_ = gridG.query(h[c:c + a.chunk].float())
            qr = qr + c
            diff = hashes[mr_] - h[qr]
            inr = diff.norm(dim=1) <= reach[qr]
            nr += torch.bincount(qr[inr], minlength=len(h))
            d2, _ = U.mahalanobis(diff, Sq[qr] + Sm_all[mr_].double())
            for i, f in enumerate(infl):
                ng[i] += torch.bincount(qr[d2 / f ** 2 <= Q95_6], minlength=len(h))
        probe_rows.append(dict(set=r.set, n08=n08.cpu().numpy(), ng=ng.cpu().numpy(), nr=nr.cpu().numpy(),
                               reach=reach.cpu().numpy()))
        if k % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(ref)}; {load_state()}', flush=True)
    report(obj_rows, pair_rows, probe_rows, infl, a, map_var_max)


def report(obj_rows, pair_rows, probe_rows, infl, a, map_var_max):
    out = []
    say = lambda s='': (print(s), out.append(s))
    say(f'# covariance gate calibration, Boreas validation (in-map sets), sigma(range) of prob_sigma_range.py; '
        f'map_var_max (99.9% of lambda_max of map tuple S) {map_var_max:.4f}')
    say('\n## 1. objects: query object at the true pose against its mutual nearest map object (within 1 m)')
    say('| set | pairs | share inside 95% gate (3 dof): ' + ' / '.join(f'x{f:g}' for f in infl) + ' | robust sigma ratio |')
    say('|---|---:|---|---:|')
    for s in IN_MAP + ['all']:
        g = [o for o in obj_rows if s == 'all' or o['set'] == s]
        if not g:
            continue
        e2 = np.concatenate([o['e2'] for o in g])
        s2 = np.concatenate([o['s2'] for o in g])
        z = e2 / s2
        ratio = np.sqrt(np.median(z) / U.chi2_quantile(0.5, 3))
        say(f'| {s} | {len(z)} | ' + ' / '.join(f'{np.mean(z / f ** 2 <= Q95_3):.3f}' for f in infl) + f' | {ratio:.2f} |')
    e2 = np.concatenate([o['e2'] for o in obj_rows])
    s2 = np.concatenate([o['s2'] for o in obj_rows])
    rq = np.concatenate([o['rng'] for o in obj_rows])
    say('\nby query range: robust sigma of |e| (m) and ratio to the predicted sigma')
    say('| range m | pairs | robust sigma (m) | predicted (m) | ratio |')
    say('|---|---:|---:|---:|---:|')
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 80), (80, 100)):
        sel = (rq >= lo) & (rq < hi)
        if sel.sum() < 30:
            continue
        rs = np.sqrt(np.median(e2[sel]) / U.chi2_quantile(0.5, 3))
        ps = np.sqrt(np.median(s2[sel]))
        say(f'| {lo}-{hi} | {int(sel.sum())} | {rs:.3f} | {ps:.3f} | {rs / ps:.2f} |')
    say('\n## 2. true tuple pairs (query variant and map tuple with the same ordered partners)')
    say('| set | pairs | inside 95% gate: ' + ' / '.join(f'x{f:g}' for f in infl) + ' | inside 0.8 m ball | median d2 (chi2_6 median 5.35) |')
    say('|---|---:|---|---:|---:|')
    for s in IN_MAP + ['all']:
        g = [o for o in pair_rows if s == 'all' or o['set'] == s]
        if not g:
            continue
        d2 = np.concatenate([o['d2'] for o in g])
        e = np.concatenate([o['e'] for o in g])
        say(f'| {s} | {len(d2)} | ' + ' / '.join(f'{np.mean(d2 / f ** 2 <= Q95_6):.3f}' for f in infl) +
            f' | {np.mean(e <= 0.8):.3f} | {np.median(d2):.2f} |')
    say(f'\n## 3. candidates per probe (mean / median), gate counts within a grid radius of {a.grid} m')
    n08 = np.concatenate([o['n08'] for o in probe_rows])
    ng = np.concatenate([o['ng'] for o in probe_rows], 1)
    nr = np.concatenate([o['nr'] for o in probe_rows])
    reach = np.concatenate([o['reach'] for o in probe_rows])
    say(f'probes {len(n08)}; reach of the gate (m): median {np.median(reach):.2f}, 90% {np.quantile(reach, .9):.2f}, '
        f'share above the grid radius {np.mean(reach > a.grid):.3f}')
    say(f'| lookup | candidates mean | median |')
    say('|---|---:|---:|')
    say(f'| ball 0.8 m | {n08.mean():.1f} | {np.median(n08):.0f} |')
    say(f'| reach ball (x1) | {nr.mean():.1f} | {np.median(nr):.0f} |')
    for i, f in enumerate(infl):
        say(f'| gate 95%, sigma x{f:g} | {ng[i].mean():.1f} | {np.median(ng[i]):.0f} |')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.name}.md').write_text('\n'.join(out) + '\n')
    np.savez_compressed(OUT / f'{a.name}_pairs.npz', d2=np.concatenate([o['d2'] for o in pair_rows]),
                        e=np.concatenate([o['e'] for o in pair_rows]),
                        set=np.concatenate([[o['set']] * len(o['d2']) for o in pair_rows]))
    print('wrote', OUT / f'{a.name}.md')


if __name__ == '__main__':
    main()
