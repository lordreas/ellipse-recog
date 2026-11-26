"""Second geometric check of the best hypotheses for LiDAR objects (agent "fwopp", docs/lidar_fw_opposite.md; the form
of ``aerial/check2.py`` of the satellite work, for 3D object centroids without directions).

A function of (query objects, map objects near the hypothesis, hypothesis pose) only: no ground truth, no image.

Per hypothesis (``check``):
1. Refit: from the hypothesis pose, unique matches (each query object takes its nearest map object within the radius;
   each map object keeps its closest query object) and a rigid 3D fit (Kabsch), with a shrinking radius.
2. Count at the refined pose with the engine's count radius and its binomial tail at the local chance rate
   (1 - exp(-rho V)), rho = local density of the map objects at each placed query object (a slab of +-``dens_h`` m
   around it, ``dens_r`` m wide).
3. Soft count both ways (score2): per query object, log((1 - pi) + pi * sum_j N(e_ij; sigma) / rho_i) against the
   local map density (a partner at the true place against Poisson clutter); per map object inside the query's view
   (the sectors of the scan up to the farthest query object of each sector), the same against the local density of
   the placed query objects. A query object without a partner costs log(1 - pi).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/fo_check.py --runs l512-tune l512-tune-ctl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402

DEFAULTS = dict(
    radii=(2.0, 1.2, 0.8),        # refit: shrinking match radius (m)
    iters=2,                      # refit iterations per radius
    min_pairs=6,                  # refit only with at least this many matches
    count_r=0.8,                  # count radius (the engine's)
    dens_r=15.0,                  # local density: horizontal radius (m)
    dens_h=2.0,                   # local density: half height of the slab (m)
    # the next four values were read from ORACLE statistics of 250 tuning scans at the refined true pose (matches within
    # 1 m: horizontal residual median 0.30 m, p90 0.71 m; vertical median 0.14 m, p90 0.41 m; query objects matched within
    # 0.8 m 0.36; map objects inside the view matched 0.068); not searched
    sigma=0.35,                   # soft count: horizontal residual scale of a true match (m)
    sigma_z=0.25,                 # soft count: vertical residual scale (m)
    prior_q=0.35,                 # chance that a query object has its partner at the true place
    prior_m=0.07,                 # chance that a map object inside the view has a query partner
    sectors=36,                   # view of the scan: sectors of the horizontal angle
    view_margin=2.0,              # a map object counts as seen if it lies this much inside its sector's reach
    min_range=3.0,
    crop=10.0,                    # crop: farthest query object plus this margin (m)
    rho_floor=2e-5,               # floor of the densities (objects per m3)
    shape_lr=None,                # option (F2e, off when None): per pair of the soft count, a likelihood ratio of
                                  # the object shapes (feature ``geom``) by the distance of the two shape vectors, in
                                  # bins of 0.1 (the last value beyond); a table read from ORACLE pairs of the tuning part
)
# F2e: the shape table, read from 200 tuning scans (true pairs at the true place against pairs at false hypotheses
# beyond 15 m, unique matches within 0.8 m; scratch study of 2026-11-26, numbers in docs/lidar_fw_opposite.md)
SHAPE_LR = [6.59, 2.34, 1.2, 0.82, 0.69, 0.66, 0.56, 0.59, 0.4, 0.19]
CTRL_M = 300.0


def kabsch(a, b):
    """R, t with b ~ R a + t (least squares)."""
    ma, mb = a.mean(0), b.mean(0)
    H = (a - ma).T @ (b - mb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, mb - R @ ma


def unique_match(p, tree, r):
    """(query index, map index (crop), distance) of the unique matches: nearest map object within r per query
    object, each map object keeps its closest query object."""
    d, j = tree.query(p, distance_upper_bound=r)
    ok = np.isfinite(d)
    qi, mj, dd = np.flatnonzero(ok), j[ok], d[ok]
    o = np.lexsort((qi, dd, mj))
    qi, mj, dd = qi[o], mj[o], dd[o]
    first = np.r_[True, mj[1:] != mj[:-1]] if len(mj) else np.zeros(0, bool)
    return qi[first], mj[first], dd[first]


def scaled(x, P):
    """z scaled so that the slab (dens_r, dens_h) is a ball of radius dens_r."""
    s = np.asarray(x, np.float64).copy()
    s[:, 2] *= P['dens_r'] / P['dens_h']
    return s


def density(at, tree_scaled, P):
    """Objects per m3 within the slab around each point of ``at`` (a tree of the scaled other set)."""
    n = tree_scaled.query_ball_point(scaled(at, P), P['dens_r'], return_length=True)
    vol = 4.0 / 3.0 * math.pi * P['dens_r'] ** 2 * P['dens_h']
    return np.maximum(n / vol, P['rho_floor'])


def soft(p, other, tree_other, rho, prior, P, fp=None, fo=None):
    """Per point of p: log((1 - prior) + prior * sum_j N(p - other_j) / rho); with the shape option (``fp``, ``fo``
    the shape vectors of p and other) each term is multiplied by the shape likelihood ratio of the pair."""
    sx, sz = P['sigma'], P['sigma_z']
    lists = tree_other.query_ball_point(p, 3.5 * max(sx, sz))
    lr = np.zeros(len(p))
    cnt = np.fromiter((len(v) for v in lists), np.int64, len(lists))
    if cnt.sum():
        qi = np.repeat(np.arange(len(p)), cnt)
        mj = np.fromiter((j for v in lists for j in v), np.int64, int(cnt.sum()))
        e = other[mj] - p[qi]
        g = np.exp(-0.5 * (e[:, 0] ** 2 + e[:, 1] ** 2) / sx ** 2 - 0.5 * e[:, 2] ** 2 / sz ** 2) / \
            ((2 * math.pi) ** 1.5 * sx * sx * sz)
        if P.get('shape_lr') is not None and fp is not None and fo is not None:
            tab = np.asarray(P['shape_lr'], np.float64)
            b = np.minimum((np.linalg.norm(fp[qi] - fo[mj], axis=1) / 0.1).astype(int), len(tab) - 1)
            g = g * tab[b]
        np.add.at(lr, qi, g)
    return np.log((1 - prior) + prior * lr / rho)


def view_mask(q, mq, P):
    """Map objects (in the query frame, ``mq``) inside the view of the scan: within the reach of their sector (the
    farthest query object of the sector less a margin), at least ``min_range`` from the sensor."""
    S = int(P['sectors'])
    aq = np.floor((np.arctan2(q[:, 1], q[:, 0]) + math.pi) / (2 * math.pi) * S).astype(int) % S
    rq = np.hypot(q[:, 0], q[:, 1])
    reach = np.zeros(S)
    np.maximum.at(reach, aq, rq)
    am = np.floor((np.arctan2(mq[:, 1], mq[:, 0]) + math.pi) / (2 * math.pi) * S).astype(int) % S
    rm = np.hypot(mq[:, 0], mq[:, 1])
    zlo, zhi = q[:, 2].min() - 1.0, q[:, 2].max() + 1.0
    return (rm <= reach[am] - P['view_margin']) & (rm >= P['min_range']) & (mq[:, 2] >= zlo) & (mq[:, 2] <= zhi)


class MapObjects:
    """Map objects with a 2D tree for crops; ``drop`` (bool) removes objects (the not-in-map control)."""

    def __init__(self, xm, f=None):
        self.xm = np.asarray(xm, np.float64)
        self.f = None if f is None else np.asarray(f, np.float64)     # shape vectors (option)
        self.tree2 = cKDTree(self.xm[:, :2])

    def crop(self, centre, radius, drop=None):
        idx = np.asarray(self.tree2.query_ball_point(np.asarray(centre)[:2], radius), np.int64)
        if drop is not None and len(idx):
            idx = idx[~drop[idx]]
        return idx


def check(q, maps: MapObjects, R, t, drop=None, prm: dict | None = None, refit: bool = True, qf=None) -> dict:
    """Statistics of one hypothesis (R (3, 3), t (3,): map = R q + t) for the query objects ``q`` (N, 3); ``qf``: their
    shape vectors (the shape option only)."""
    P = dict(DEFAULTS, **(prm or {}))
    q = np.asarray(q, np.float64)
    R, t = np.asarray(R, np.float64), np.asarray(t, np.float64)
    n = len(q)
    reach = float(np.hypot(q[:, 0], q[:, 1]).max()) + P['crop']
    idx = maps.crop(t, reach, drop)
    mx = maps.xm[idx]
    out = dict(n=n, n_map=len(idx), iters=0)
    if len(mx) < 3:
        out.update(c08=0, t08=0.0, fwd=n * math.log(1 - P['prior_q']), rev=0.0, score2=n * math.log(1 - P['prior_q']),
                   R=R, t=t, n_view=0, c_rev=0)
        return out
    tree = cKDTree(mx)
    if refit:
        for r in P['radii']:
            for _ in range(int(P['iters'])):
                qi, mj, _ = unique_match(q @ R.T + t, tree, r)
                if len(qi) < P['min_pairs']:
                    break
                R, t = kabsch(q[qi], mx[mj])
                out['iters'] += 1
    p = q @ R.T + t
    stree = cKDTree(scaled(mx, P))
    rho = density(p, stree, P)
    qi, mj, dd = unique_match(p, tree, P['count_r'])
    k = len(qi)
    pch = float(np.mean(1 - np.exp(-rho * 4.0 / 3.0 * math.pi * P['count_r'] ** 3)))
    out.update(c08=k, t08=float(L.tail(np.array([k]), n, np.array([pch]))[0]), pch=pch,
               res_med=float(np.median(dd)) if k else P['count_r'])
    mf = maps.f[idx] if maps.f is not None else None
    fwd = soft(p, mx, tree, rho, P['prior_q'], P, qf, mf)
    out['fwd'] = float(fwd.sum())
    # reverse: map objects inside the view of the scan against the placed query objects
    mq = (mx - t) @ R                                  # map objects in the query frame
    vis = view_mask(q, mq, P)
    out['n_view'] = int(vis.sum())
    if vis.any():
        ptree = cKDTree(p)
        rq = density(mx[vis], cKDTree(scaled(p, P)), P)
        rev = soft(mx[vis], p, ptree, rq, P['prior_m'], P, None if mf is None else mf[vis], qf)
        out['rev'] = float(rev.sum())
        out['c_rev'] = int(np.isfinite(ptree.query(mx[vis], distance_upper_bound=P['count_r'])[0]).sum())
    else:
        out['rev'], out['c_rev'] = 0.0, 0
    out['score2'] = out['fwd'] + out['rev']
    out['R'], out['t'] = R, t
    return out


# ---- driver: the best N hypotheses of stored lists ---------------------------------------------------------------------
def load_lists(name: str):
    import pandas as pd
    d = pd.read_csv(L.OUT / 'runs' / f'{name}.csv')
    z = dict(np.load(L.OUT / 'runs' / f'{name}.npz'))      # in memory (an NpzFile reads an array at every access)
    return d, z


def hyp_order(z, i: int, n: int, chance, order: str) -> np.ndarray:
    """Indices of the groups of scan i in the list order: 'choose' (the vote), 'count' (count, ties votes) or 'tail'
    (binomial tail of the count at the chance rate of the group's place)."""
    a, b = int(z['g_off'][i]), int(z['g_off'][i + 1])
    cnt, vts = z['g_count'][a:b].astype(np.float64), z['g_votes'][a:b].astype(np.float64)
    if order == 'choose':
        return np.arange(b - a)
    if order == 'count':
        return np.lexsort((-vts, -cnt))
    from ellipse_recog.core.decision import chance_at
    p = np.array([chance_at(chance, tt) for tt in z['g_t'][a:b]])
    tl = L.tail(cnt, n, p)
    return np.lexsort((-vts, -cnt, -tl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='list names (fo_run.py outputs), e.g. l512-tune')
    ap.add_argument('--N', type=int, default=64)
    ap.add_argument('--order', default='tail', choices=['choose', 'count', 'tail'])
    ap.add_argument('--tag', default='c1')
    ap.add_argument('--prm', default='', help='JSON overrides of DEFAULTS')
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    prm = json.loads(a.prm) if a.prm else {}
    k_part, n_part = (int(v) for v in a.part.split('/'))
    from ellipse_recog.cross import data as D
    from ellipse_recog.landmarks.map import LandmarkMap
    lm = LandmarkMap.load(D.MAPS['fw'] / 'landmarks.npz')
    shape = prm.get('shape_lr') is not None
    if shape and prm['shape_lr'] == 'default':
        prm['shape_lr'] = SHAPE_LR
    maps = MapObjects(lm.xyz, np.load(D.MAPS['fw'] / 'landmarks.npz')['f_geom'] if shape else None)
    cache = D.frozen_cache_dir()
    chance = dict(np.load(L.work_root() / 'demos' / 'scale' / 'kernels' / 'chance' /
                          'freeway-ours-681279b46ff1-r0.8.npz'))
    chance = dict(key=chance['key'], p=chance['p'], cell=float(chance['cell']), origin=chance['origin'],
                  default=float(chance['default']))
    for name in a.runs:
        d, z = load_lists(name)
        kind = name.split('-')[1]
        ctl = name.endswith('-ctl')
        Q = {q['uid']: q for q in L.queries(kind)}
        out = L.OUT / 'check' / f'{a.tag}-{name}-n{a.N}-{a.order}.part{k_part}of{n_part}.npz'
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            print(f'{out} exists', flush=True)
            continue
        recs = []
        t0 = time.time()
        for i in range(k_part, len(d), n_part):
            uid = str(d.uid[i])
            q = Q[uid]
            x = q['x']
            T = q['T']
            drop = None
            if ctl:                                    # the control map: objects within 300 m of the truth removed
                drop = np.hypot(maps.xm[:, 0] - T[0, 3], maps.xm[:, 1] - T[1, 3]) <= CTRL_M
            a0, b0 = int(z['g_off'][i]), int(z['g_off'][i + 1])
            if b0 == a0:
                continue
            o = hyp_order(z, i, len(x), chance, a.order)[:a.N]
            qf = None
            if shape:                                  # the query objects' shape vectors (landmark cache)
                qf = np.load(cache / uid[:2] / f'{uid}.npz')['f_geom'].astype(np.float64)
                if len(qf) != len(x):
                    raise RuntimeError(f'{uid}: shape vectors and objects differ')
            for rank, g in enumerate(o):
                R0, t0g = z['g_R'][a0 + g], z['g_t'][a0 + g]
                st = check(x, maps, R0, t0g, drop, prm, qf=qf)
                rec = dict(i=i, rank=rank, g=int(g), score2=st['score2'], fwd=st['fwd'], rev=st['rev'], c08=st['c08'],
                           t08=st['t08'], n_view=st['n_view'], c_rev=st['c_rev'], iters=st['iters'],
                           count=int(z['g_count'][a0 + g]), votes=int(z['g_votes'][a0 + g]))
                rec.update({f'R{j}': v for j, v in enumerate(np.asarray(st['R']).ravel())})
                rec.update(tx=st['t'][0], ty=st['t'][1], tz=st['t'][2])
                recs.append(rec)
            if (i // n_part) % 50 == 0:
                print(f'{name} {a.part}: scan {i}/{len(d)}, {time.time() - t0:.0f} s', flush=True)
        import pandas as pd
        df = pd.DataFrame(recs)
        np.savez(str(out) + '.tmp.npz', **{c: df[c].values for c in df.columns}, prm=json.dumps(dict(DEFAULTS, **prm)))
        Path(str(out) + '.tmp.npz').replace(out)
        print(f'{name}: {len(df)} hypotheses -> {out} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
