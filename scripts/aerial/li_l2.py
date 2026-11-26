"""L2: exact local consensus with interval stabbing in place of the refit of the second check (agent "litideas",
docs/sat_litideas.md; tune part only).

For each of the best N hypotheses of a vote list: in a window around the hypothesis pose (+-``--win`` m,
+-``--win-deg`` deg; scale fixed, or several scale values), the pose with the largest number of matched query
corners. Translation: a lattice of ``--step`` m. For each lattice point every candidate pair (query corner, map corner
whose edge direction agrees within ``--tol`` deg for some heading of the window) is an inlier on an interval of the
heading: the intersection of the position interval (the placed corner within ``--r`` m of the map corner; a circle
against a disc, solved in closed form), the direction interval and the window. The intervals of one query corner are
joined (a query corner counts once), then the heading in the most intervals is found by sorting the interval ends
and a sweep. Exact in heading and scale value, exact on the translation lattice. No truth.

Output per hypothesis (statistics file results/li-l2-stats-<name>.npz, arrays (queries, N), list order):
``kmax`` (the exact count at radius r), the pose (``head, tx, ty, scale``), ``tail_t`` and ``tail_d`` (the binomial
tail of ``kmax`` with the chance rate of ``check2``: local density, direction share 20/90 or local), ``lsd`` (score2
of ``check2`` at that pose without refit) and the time per hypothesis.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/li_l2.py \
        --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa --N 300 --name s0-r1 [--scales 1] [--workers 4]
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

PERIOD = math.pi / 2
_G = {}


def stab(q, qd, mx, md, tree, h0, t0, s, r, tol, win, win_h, step):
    """Exact maximum count on the lattice window. Returns (kmax, heading, t (2,), n_pairs)."""
    n = len(q)
    qs_ = q * s
    rho = np.maximum(np.hypot(qs_[:, 0], qs_[:, 1]), 1e-6)
    alpha = np.arctan2(qs_[:, 1], qs_[:, 0])
    p0 = C2.place(q, h0, t0, s)
    reach = r + win * math.sqrt(2) + 2 * rho * math.sin(win_h / 2) + 0.01
    nb = tree.query_ball_point(p0, reach)
    lens = np.fromiter((len(x) for x in nb), np.int64, n)
    if not lens.sum():
        return 0, h0, np.asarray(t0, np.float64), 0
    qi = np.repeat(np.arange(n), lens)
    mj = np.fromiter((j for x in nb for j in x), np.int64, int(lens.sum()))
    # direction interval of each pair, relative to h0: theta in [cd - tol, cd + tol] (the only copy near the window)
    cd = C2.wrap(md[mj] - qd[qi] - h0, PERIOD)
    ok = np.abs(cd) <= tol + win_h
    qi, mj, cd = qi[ok], mj[ok], cd[ok]
    npair = len(qi)
    if not npair:
        return 0, h0, np.asarray(t0, np.float64), 0
    dlo, dhi = np.maximum(cd - tol, -win_h), np.minimum(cd + tol, win_h)
    w0 = mx[mj] - np.asarray(t0)[:2]                   # map corner relative to the window centre
    K = int(round(win / step))
    n1 = 2 * K + 1
    g = np.arange(-K, K + 1) * step
    ga, gb = np.meshgrid(g, g, indexing='ij')
    lat = np.c_[ga.ravel(), gb.ravel()]                # lattice offsets (L, 2); index = (a + K) * n1 + (b + K)
    # lattice points of each pair's annulus (| |w - t| - rho | <= r), column by column (x = a step)
    rp = rho[qi]
    lo2 = np.maximum(rp - r, 0.0) ** 2
    hi2 = (rp + r) ** 2
    dx = w0[:, 0, None] - g[None, :]                   # (pairs, columns)
    B2 = hi2[:, None] - dx * dx
    A2 = lo2[:, None] - dx * dx
    okc = B2 >= 0
    pp, aa = np.nonzero(okc)
    Bv = np.sqrt(B2[pp, aa])
    Av = np.sqrt(np.maximum(A2[pp, aa], 0.0))
    wy = w0[pp, 1]
    segs = []
    one = Av <= 0                                      # the annulus covers the column's middle: one interval
    for y0, y1, sel in ((wy - Bv, wy - Av, ~one), (wy + Av, wy + Bv, ~one), (wy - Bv, wy + Bv, one)):
        b0 = np.maximum(np.ceil(y0[sel] / step - 1e-9), -K).astype(np.int64)
        b1 = np.minimum(np.floor(y1[sel] / step + 1e-9), K).astype(np.int64)
        m = b1 >= b0
        segs.append((pp[sel][m], aa[sel][m], b0[m], b1[m]))
    sp = np.concatenate([s[0] for s in segs])
    sa = np.concatenate([s[1] for s in segs])
    sb0 = np.concatenate([s[2] for s in segs])
    sb1 = np.concatenate([s[3] for s in segs])
    cnt = sb1 - sb0 + 1
    if not cnt.sum():
        return 0, h0, np.asarray(t0, np.float64), npair
    rep = np.repeat(np.arange(len(sp)), cnt)
    bb = sb0[rep] + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    pp, aa = sp[rep], sa[rep]
    vx = w0[pp, 0] - g[aa]
    vy = w0[pp, 1] - bb * step
    d_ = np.hypot(vx, vy)
    rh = rho[qi[pp]]
    keep = np.abs(d_ - rh) <= r                        # the exact test (the column bounds are rounded)
    pp, aa, bb, vx, vy, d_, rh = pp[keep], aa[keep], bb[keep], vx[keep], vy[keep], d_[keep], rh[keep]
    kap = (rh * rh + d_ * d_ - r * r) / (2 * rh * np.maximum(d_, 1e-9))
    wd = np.arccos(np.clip(kap, -1.0, 1.0))
    cen = np.arctan2(vy, vx) - alpha[qi[pp]] - h0
    cen = np.mod(cen + math.pi, 2 * math.pi) - math.pi
    lo = np.maximum(cen - wd, dlo[pp])
    hi = np.minimum(cen + wd, dhi[pp])
    good = lo <= hi
    k = aa[good] * n1 + (bb[good] + K)
    i = qi[pp[good]]
    lo, hi = lo[good], hi[good]
    if not len(k):
        return 0, h0, np.asarray(t0, np.float64), npair
    # join the intervals of one query corner at one lattice point
    o = np.lexsort((lo, i, k))
    k, i, lo, hi = k[o], i[o], lo[o], hi[o]
    newg = np.r_[True, (k[1:] != k[:-1]) | (i[1:] != i[:-1])]
    gr = np.cumsum(newg) - 1                           # dense group rank (increasing)
    big = 10.0                                         # angles lie in [-win_h, win_h], far below 10 rad
    cm = np.maximum.accumulate(hi + gr * big)
    prev = np.r_[-np.inf, cm[:-1]]
    news = newg | (lo + gr * big > prev)
    st = np.flatnonzero(news)
    s_lo, s_k = lo[st], k[st]
    s_hi = np.maximum.reduceat(hi, st)
    # sweep: +1 at the start, -1 at the end (closed intervals: starts first at equal angles)
    ev_k = np.r_[s_k, s_k]
    ev_a = np.r_[s_lo, s_hi]
    ev_t = np.r_[np.ones(len(st), np.int64), -np.ones(len(st), np.int64)]
    o = np.lexsort((-ev_t, ev_a, ev_k))
    ev_k, ev_a, ev_t = ev_k[o], ev_a[o], ev_t[o]
    cum = np.cumsum(ev_t)                              # every lattice point's events sum to 0
    kmax = int(cum.max())
    ties = np.flatnonzero(cum == kmax)
    tk = ev_k[ties]
    # among the lattice points with the maximum count: the one nearest to their mean (a plateau's centre)
    cand = np.unique(tk)
    m = lat[cand].mean(0)
    best_l = cand[np.argmin(np.hypot(*(lat[cand] - m).T))]
    e = ties[np.flatnonzero(tk == best_l)[0]]
    th = h0 + 0.5 * (ev_a[e] + ev_a[e + 1])           # middle of the maximum's heading range
    return kmax, float(th), np.asarray(t0, np.float64)[:2] + lat[best_l], npair


def chance(p, qdm, mx, md, tree, r, tol, dens_r=20.0):
    """Mean chance rate of a match at radius r: (1 - exp(-rho pi r^2)) f with the local density rho (as check2) and
    f = 2 tol / 90 deg (``t``) or the local direction share (``d``)."""
    rho = tree.query_ball_point(p, dens_r, return_length=True) / (math.pi * dens_r ** 2)
    a = 1 - np.exp(-rho * math.pi * r * r)
    fq = C2.DirDensity(md).share(qdm, tol)
    return float(np.mean(a * min(1.0, 2 * tol / PERIOD))), float(np.mean(a * fq))


def work(args):
    qi, N = args
    z, Qs, cmap, P = _G['z'], _G['Qs'], _G['cmap'], _G['P']
    q, qd, qs = Qs[qi]
    keys = ('kmax', 'head', 'tx', 'ty', 'scale', 'tail_t', 'tail_d', 'lsd', 'npair', 'ms', 'ms_stab')
    out = {k: np.full(N, np.nan) for k in keys}
    tol = math.radians(P['tol'])
    win_h = math.radians(P['win_deg'])
    for k in range(N):
        if z['count'][qi, k] < 0 or not np.isfinite(z['head'][qi, k]):
            continue
        t0 = time.perf_counter()
        h0, tt0 = float(z['head'][qi, k]), z['t'][qi, k, :2].astype(np.float64)
        p0 = C2.place(q, h0, tt0, 1.0)
        m = P['win'] + 24.0 + 2 * np.hypot(*q.T).max() * math.sin(win_h / 2)
        idx = cmap.crop(p0.min(0) - m, p0.max(0) + m)
        mx, md = cmap.x[idx], cmap.d[idx]
        if len(mx) < 3:
            continue
        from scipy.spatial import cKDTree
        tree = cKDTree(mx)
        best = None
        for s in P['scales']:
            r_ = stab(q, qd, mx, md, tree, h0, tt0, s, P['r'], tol, P['win'], win_h, P['step'])
            if best is None or r_[0] > best[0][0]:
                best = (r_, s)
        (kmax, th, tt, npair), s = best
        t1 = time.perf_counter()
        p = C2.place(q, th, tt, s)
        # the chance rate on the map crop of check2 (placed query box plus its margin)
        lo, hi = p.min(0) - 24.0, p.max(0) + 24.0
        cm = (mx[:, 0] >= lo[0]) & (mx[:, 0] < hi[0]) & (mx[:, 1] >= lo[1]) & (mx[:, 1] < hi[1])
        pt, pd = chance(p, qd + th, mx, md[cm], tree, P['r'], tol)
        st = C2.check2(q, qd, qs, cmap, th, tt, s, None, refit=False)
        out['kmax'][k], out['head'][k], out['tx'][k], out['ty'][k], out['scale'][k] = kmax, th, tt[0], tt[1], s
        out['tail_t'][k] = C2.tail(kmax, len(q), pt)
        out['tail_d'][k] = C2.tail(kmax, len(q), pd)
        out['lsd'][k] = st['llr_dd'] + st['llr_rev_dd']
        out['npair'][k] = npair
        out['ms_stab'][k] = 1e3 * (t1 - t0)
        out['ms'][k] = 1e3 * (time.perf_counter() - t0)
    return qi, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--name', required=True)
    ap.add_argument('--r', type=float, default=1.0, help='match radius of the count (m)')
    ap.add_argument('--tol', type=float, default=10.0)
    ap.add_argument('--win', type=float, default=10.0)
    ap.add_argument('--win-deg', type=float, default=10.0)
    ap.add_argument('--step', type=float, default=0.5)
    ap.add_argument('--scales', default='1', help='comma list of scale values (relative to the rangefinder)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--queries', default='0:204')
    a = ap.parse_args()
    P = dict(r=a.r, tol=a.tol, win=a.win, win_deg=a.win_deg, step=a.step,
             scales=[float(v) for v in a.scales.split(',')])
    z = dict(np.load(f'{LC.RES}/{a.list}.npz'))
    fr, Qs = QC.load(0)
    assert np.array_equal(z['frame'], fr)
    q0, q1 = (int(v) for v in a.queries.split(':'))
    qsel = list(range(q0, min(q1, len(fr))))
    t0 = time.time()
    cmap = C2.CornerMap.load(LC.MAPFILE)
    print(f'map {len(cmap.x)} corners, {time.time() - t0:.0f} s; {len(qsel)} queries, N {a.N}, {P}', flush=True)
    _G.update(z=z, Qs=Qs, cmap=cmap, P=P)
    res = {}
    t1 = time.time()
    jobs = [(qi, a.N) for qi in qsel]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.workers) as pool:
            for n_done, (qi, o) in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
                res[qi] = o
                if n_done % 10 == 0:
                    print(f'query {n_done + 1}/{len(jobs)}, {time.time() - t1:.0f} s', flush=True)
    else:
        for job in jobs:
            qi, o = work(job)
            res[qi] = o
    keys = list(next(iter(res.values())).keys())
    S = {k: np.full((len(fr), a.N), np.nan) for k in keys}
    for qi, o in res.items():
        for k in keys:
            S[k][qi] = o[k]
    path = f'{LC.RES}/li-l2-stats-{a.name}.npz'
    np.savez(path + '.tmp.npz', frame=fr, list=a.list, N=a.N, strip=0, prm=repr(P), queries=np.array(qsel), **S)
    os.replace(path + '.tmp.npz', path)
    ms = S['ms'][np.isfinite(S['ms'])]
    print(f'wrote {path}: {len(ms)} hypotheses, {np.median(ms):.0f} ms median, {ms.mean():.0f} ms mean per hypothesis '
          f'(one worker); wall {time.time() - t1:.0f} s with {a.workers} workers', flush=True)


if __name__ == '__main__':
    main()
