"""LiDAR row of the dims study (brief "dims", part C; docs/sat_dims.md): Boreas Glen Shields validation (523 queries,
the query pack ``demos/cross/queries/gs-val.npz`` = the landmarks that ``ours_gpu_tri_comb`` gets; map
``maps/outbound/ours-681279b46ff1/landmarks.npz``, 68,699 objects). Statistics only.

Tuples with gravity (z up): the pool rule (each object with every k - 1 of its 8 nearest within 25 m, span 4-40 m;
the values of ``ours_gpu_tri_comb``), order on horizontal distances, numbers: L, x and y of the further points in the
frame of AB, then z - z_A of every further point (3k - 4 numbers; k = 3: today's 5 numbers of ``core/triples``).
Variants drop numbers (z, then the across number) or add points / a level (two triples that share a corner).
Per query (ORACLE): tuples with all objects found again (nearest map object within 1 m at the true pose), the map
built the same tuple, the numbers within the tolerance (0.8 m, the hash radius of the reference). Chance: every query
against the map tuples of 20 windows of 150 m radius more than 500 m from its true position.

    scripts/tools/mem_run.sh 8 <gpu_lock> shared env -u PYTHONPATH uv run python scripts/aerial/dm_lidar.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dm_lib as D  # noqa: E402

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
MAP = f'{WORK}/maps/outbound/ours-681279b46ff1/landmarks.npz'
PACK = f'{WORK}/demos/cross/queries/gs-val.npz'
OUT = f'{WORK}/demos/aerial/diag'
SP = dict(take=8, nbr=25.0, smin=4.0, smax=40.0)
FOUND = 1.0
SLACK = 0.1

# name: (k, columns kept of the full 3k - 4 numbers (None = all), level-2 pairs)
VARS = {'t5': (3, None, 5), 't4_noz2': (3, [0, 1, 2, 3], 4), 't3_noz': (3, [0, 1, 2], 3), 't3_L_dz': (3, [0, 3, 4], 3),
        'q8': (4, None, 8), 'q5_noz': (4, [0, 1, 2, 3, 4], 5), 'l2_11': ('l2', None, 11),
        'l2_7_noz': ('l2', [0, 1, 2, 3, 4, 5, 6, 7, 8], 7)}
TOLS = [0.5, 0.8, 1.2, 1.6]


def numbers(P):
    """Ordered tuples P (n, k, 3) -> (n, 3k - 4) numbers."""
    L, xs, ys, _, _ = D.frame_numbers(P[..., :2], np.zeros(P.shape[:2]))
    cols = [L[:, None]]
    for i in range(xs.shape[1]):
        cols += [xs[:, i:i + 1], ys[:, i:i + 1]]
    cols.append(P[:, 1:, 2] - P[:, :1, 2])
    return np.concatenate(cols, 1)


def build(x, k, anchors=None):
    """Tuples of the pool rule (3D distances, as the engine pools) in canonical order (horizontal distances)."""
    if k == 'l2':                                       # two triples that share one corner (dense: 4 nearest)
        O = D.tuples_k(x, 3, anchors=anchors, take=4, nbr=SP['nbr'], smin=SP['smin'], smax=SP['smax'])
        if not len(O):
            return np.zeros((0, 6), np.int64)
        O = np.take_along_axis(O, D.canonical_order(x[O][..., :2]), 1)
        c = x[O].mean(1)
        kk = min(25, len(O))
        d, nb = cKDTree(c).query(c, k=kk)
        d, nb = d[:, 1:], nb[:, 1:]
        sh = (O[:, None, :, None] == O[np.where(np.isfinite(d), nb, 0)][:, :, None, :]).sum((2, 3))
        ok = (d <= 15.0) & (sh == 1)
        ok &= np.cumsum(ok, 1) <= 4
        i = np.repeat(np.arange(len(O)), kk - 1).reshape(len(O), kk - 1)[ok]
        Pr = np.unique(np.sort(np.column_stack([i, nb[ok]]), 1), axis=0)
        Lh = np.linalg.norm(x[O[:, 1], :2] - x[O[:, 0], :2], axis=1)
        sw = Lh[Pr[:, 1]] > Lh[Pr[:, 0]]
        Pr[sw] = Pr[sw][:, ::-1]
        return np.concatenate([O[Pr[:, 0]], O[Pr[:, 1]]], 1)
    T = D.tuples_k(x, k, anchors=anchors, **SP)
    if not len(T):
        return T
    return np.take_along_axis(T, D.canonical_order(x[T][..., :2]), 1)


def build_kf(xm, kf_obj, kfs, fam, centre=None, radius=None):
    """Map tuples of the keyframe rule of ``ours_gpu_tri_comb`` (``methods/ours.keyframe_index``): the pool rule on the
    objects each keyframe observed (the density of one scan), union over the keyframes ``kfs``. ``centre``/``radius``:
    keep the tuples whose first object lies within radius (horizontal) of centre."""
    parts = []
    for k in kfs:
        ids = kf_obj[k]
        if len(ids) < 3:
            continue
        T = build(xm[ids], fam)
        if len(T):
            parts.append(ids[T])
    if not parts:
        return np.zeros((0, 6 if fam == 'l2' else fam), np.int64)
    T = np.concatenate(parts)
    key = np.sort(T, 1)
    _, u = np.unique(key, axis=0, return_index=True)
    T = T[np.sort(u)]
    if centre is not None:
        T = T[np.linalg.norm(xm[T[:, 0], :2] - centre[:2], axis=1) <= radius]
    return T


def count_pairs(kq, km, radii, chunk=1024):
    """Pairs within each radius (Euclidean), counted on the GPU without storing them (one host sync per call); kq, km
    numpy, km sorted by col 0 inside."""
    import torch
    o = np.argsort(km[:, 0], kind='stable')
    kt = torch.as_tensor(km[o], dtype=torch.float32, device='cuda')
    oq = np.argsort(kq[:, 0], kind='stable')
    kqs = kq[oq]
    qt = torch.as_tensor(kqs, dtype=torch.float32, device='cuda')
    rmax = max(radii)
    starts = np.arange(0, len(kqs), chunk)
    ends = np.minimum(starts + chunk, len(kqs))
    lo = np.searchsorted(km[o][:, 0], kqs[starts, 0] - rmax)
    hi = np.searchsorted(km[o][:, 0], kqs[ends - 1, 0] + rmax, side='right')
    rr = torch.as_tensor(radii, dtype=torch.float32, device='cuda')
    n = torch.zeros(len(radii), dtype=torch.int64, device='cuda')
    for s, e, l_, h_ in zip(starts, ends, lo, hi):
        q = qt[s:e]
        for w0 in range(int(l_), int(h_), 8192):
            d = torch.cdist(q, kt[w0:min(int(h_), w0 + 8192)], compute_mode='donot_use_mm_for_euclid_dist')
            for i, r in enumerate(radii):
                n[i] += (d <= r).sum()
    return n.cpu().numpy()


def query_desc(x, T, k):
    if k == 'l2':                                       # both member orders, canonical members
        T2 = np.concatenate([T, np.concatenate([T[:, 3:], T[:, :3]], 1)])
        ti = np.r_[np.arange(len(T)), np.arange(len(T))]
        return ti, numbers(x[T2])
    ti, perm = D.query_orderings(x[T][..., :2], SLACK)
    Tord = np.take_along_axis(T[ti], perm, 1)
    return ti, numbers(x[Tord])


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--queries', type=int, default=0)
    ap.add_argument('--windows', type=int, default=20)
    ap.add_argument('--qstep', type=int, default=4, help='queries of the chance part (every n-th)')
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    mz = np.load(MAP)
    xm = mz['xyz'].astype(np.float64)
    pk = np.load(PACK)
    off, xq_all, Tgt = pk['off'], pk['x'].astype(np.float64), pk['T_gt']
    nq = len(off) - 1 if not a.queries else a.queries
    tree = cKDTree(xm)
    kfpos = mz['keyframes'][:, :3, 3]
    kft = cKDTree(kfpos[:, :2])
    ob_kf, ob_ow = mz['obs_kf'], mz['obs_owner']
    o = np.argsort(ob_kf, kind='stable')
    kf_obj = np.split(ob_ow[o], np.searchsorted(ob_kf[o], np.arange(1, len(kfpos))))
    kf_obj = [np.unique(v[v >= 0]) for v in kf_obj]
    rng = np.random.default_rng(0)
    rows, chance = [], []
    centres = xm[rng.choice(len(xm), a.windows, replace=False)]
    wcache = {}
    fams = sorted({v[0] for v in VARS.values()}, key=str)
    for qi in range(nq):
        xq = xq_all[off[qi]:off[qi + 1]]
        p = xq @ Tgt[qi, :3, :3].T + Tgt[qi, :3, 3]
        d, j = tree.query(p, distance_upper_bound=FOUND)
        mq = np.where(np.isfinite(d), j, -1)
        near = np.unique(np.concatenate(tree.query_ball_point(p, 60.0)))
        for fam in fams:
            T = build(xq, fam)
            kfs = kft.query_ball_point(Tgt[qi, :2, 3], 40.0)
            mT = build_kf(xm, kf_obj, kfs, fam)
            pool = {tuple(sorted(r)): i for i, r in enumerate(mT.tolist())}
            m3 = mq[T] if len(T) else np.zeros((0, T.shape[1] if T.ndim == 2 else 3), int)
            nd = np.array([len(set(r)) for r in T.tolist()])
            found = (m3 >= 0).all(1) & (np.array([len(set(r)) for r in m3.tolist()]) == nd) if len(T) else np.zeros(0, bool)
            pidx = np.array([pool.get(tuple(sorted(m3[i].tolist())), -1) if found[i] else -1 for i in range(len(T))])
            ip = np.flatnonzero(pidx >= 0)
            dist = {}
            if len(ip):
                mt = mT[pidx[ip]]
                qord = np.array([[int(np.flatnonzero(mq[T[i]] == u)[0]) for u in mt[n]] for n, i in enumerate(ip)])
                nqn = numbers(xq[np.take_along_axis(T[ip], qord, 1)])
                nmn = numbers(xm[mt])
                for v, (k, cols, _) in VARS.items():
                    if k != fam:
                        continue
                    c = slice(None) if cols is None else cols
                    dist[v] = np.linalg.norm(nqn[:, c] - nmn[:, c], axis=1)
            for v, (k, cols, nn) in VARS.items():
                if k != fam:
                    continue
                for r in TOLS:
                    rows.append(dict(q=qi, variant=v, numbers=nn, r=r, formed=len(T), found=int(found.sum()),
                                     in_pool=len(ip), in_tol=int(np.sum(dist[v] <= r)) if v in dist else 0))
            # chance: map tuples of windows far from the truth
            if qi % a.qstep == 0 and len(T):
                kq = numbers(xq[T])                       # canonical order only (no near-tie orderings)
                for w, c in enumerate(centres):
                    if np.linalg.norm(c[:2] - p.mean(0)[:2]) <= 500.0:
                        continue
                    if (w, fam) not in wcache:                 # map tuples of the window (fixed windows, cached)
                        mw_ = build_kf(xm, kf_obj, kft.query_ball_point(c[:2], 140.0), fam, c, 100.0)
                        wcache[(w, fam)] = (len(mw_), numbers(xm[mw_]) if len(mw_) else None)
                    nmw, km = wcache[(w, fam)]
                    if not nmw:
                        continue
                    mw = np.zeros(nmw)
                    for v, (k, cols, _) in VARS.items():
                        if k != fam:
                            continue
                        cc = slice(None) if cols is None else cols
                        nn = count_pairs(kq[:, cc], km[:, cc], TOLS)
                        for r, n in zip(TOLS, nn):
                            chance.append(dict(q=qi, variant=v, r=r, window=w, cand=int(n), nq=len(T), nm=len(mw)))
        if qi % 50 == 0:
            print(f'query {qi}/{nq}', flush=True)
    df = pd.DataFrame(rows)
    ch = pd.DataFrame(chance)
    df.to_csv(f'{OUT}/dm_lidar_true.csv', index=False)
    ch.to_csv(f'{OUT}/dm_lidar_chance.csv', index=False)
    out = []
    for (v, r), x in df.groupby(['variant', 'r']):
        c = ch[(ch.variant == v) & (ch.r == r)]
        p = c.cand.sum() / max((c.nq * c.nm).sum(), 1)
        out.append(dict(variant=v, numbers=int(x.numbers.iloc[0]), r=r, bits=-math.log2(p) if p > 0 else np.inf,
                        pairs_tested=float((c.nq * c.nm).sum()), formed=x.formed.median(), found=x.found.median(),
                        in_pool=x.in_pool.median(), in_tol_med=x.in_tol.median(),
                        in_tol_q25=x.in_tol.quantile(.25), kept_share=x.in_tol.sum() / max(x.found.sum(), 1),
                        queries_with_true=int((x.in_tol > 0).sum()),
                        cand_per_query_per_map_tuple=float(c.cand.sum() / max(c.nq.sum(), 1) / max(c.nm.mean(), 1))))
    t = pd.DataFrame(out)
    t.to_csv(f'{OUT}/dm_lidar_table.csv', index=False)
    pd.set_option('display.width', 250)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
