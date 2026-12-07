"""Task 2 tables of docs/tuple_selectivity.md (ORACLE: the labels come from the ground truth of development queries).

  analysis.py table [--sets kitti13,nclt,mulran]       attribute tests on the candidates of pairs.py cands
  analysis.py small [--sets ...]                       smaller tuples: one oriented corner, a pair of oriented corners

Per test: share of the true candidates kept, factor by which the (weighted) chance candidates fall, bits = log2(factor).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import attrs as A  # noqa: E402,I001

PD = C.OUT / 'pairs'
DEG = np.pi / 180
SUB_CHANCE = 400_000


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load(name):
    Q = dict(np.load(PD / f'{name}_queries.npz'))
    M = dict(np.load(PD / f'{name}_map.npz'))
    K = dict(np.load(PD / f'{name}_cands.npz'))
    return Q, M, K


def features(name):
    """Per candidate: heading, residuals and the per-landmark quantities of every test."""
    Q, M, K = load(name)
    # chance rows: a weighted random sample of SUB_CHANCE rows (weight 1 each, scaled to the total weight); true rows all
    t, w = K['true'], K['w'].astype(np.float64)
    ch = np.flatnonzero(~t)
    if len(ch) > SUB_CHANCE:
        rng = np.random.default_rng(7)
        pick = rng.choice(ch, SUB_CHANCE, replace=True, p=w[ch] / w[ch].sum())
        tot = w[ch].sum()
        sel = np.r_[np.flatnonzero(t), pick]
        K = {k: (v[sel] if hasattr(v, '__len__') and len(v) == len(t) else v) for k, v in K.items()}
        K['w'] = np.r_[np.ones(int(t.sum())), np.full(SUB_CHANCE, tot / SUB_CHANCE)]
    q, m = K['q'].astype(np.int64), K['m'].astype(np.int64)
    xq, xm = Q['x'][q], M['xyz'][m]                       # (n, 3, 3)
    cq = xq - xq.mean(1, keepdims=True)
    cm = xm - xm.mean(1, keepdims=True)
    s = (cq[..., 0] * cm[..., 1] - cq[..., 1] * cm[..., 0]).sum(1)
    c = (cq[..., 0] * cm[..., 0] + cq[..., 1] * cm[..., 1]).sum(1)
    th = np.arctan2(s, c)
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
    rx = ct * cq[..., 0] - st * cq[..., 1]
    ry = st * cq[..., 0] + ct * cq[..., 1]
    res = np.sqrt((rx - cm[..., 0]) ** 2 + (ry - cm[..., 1]) ** 2 + (cq[..., 2] - cm[..., 2]) ** 2)
    F = dict(true=K['true'], w=K['w'].astype(np.float64), dist=K['dist'], th=th, res=res, qi=K['qi'],
             probe_comp=K['probe_comp'])
    F['tq'], F['tm'] = Q['tag'][q], M['tag'][m]
    F['band_q'], F['band_m'] = Q['band'][q], M['band'][m].astype(np.int64)
    F['top_q'], F['top_m'] = Q['top'][q], M['top'][m]
    F['beta_q'], F['beta_m'] = Q['beta'][q], M['beta'][m]
    F['beta_R'] = M['beta_R'][m]
    F['om_q'], F['om_m'] = Q['omega'][q], M['omega'][m]
    F['cv_q'], F['cv_m'] = Q['convex'][q], M['convex'][m].astype(np.int64)
    F['ax_q'], F['ax_m'] = Q['axis'][q], M['axis'][m]
    F['el_q'], F['el_m'] = Q['elong'][q], M['elong'][m]
    bank = np.round(th / (2 * np.pi / A.BANKS)).astype(np.int64) % A.BANKS
    cqb = Q['code_banks'][q, bank[:, None].repeat(3, 1)]
    F['code_q'], F['code_m'] = cqb, M['code'][m]
    F['ham'] = A.popcount(np.bitwise_xor(cqb.astype(np.uint64), F['code_m'].astype(np.uint64)))
    F['code_ok'] = (cqb > 0) & (F['code_m'] > 0)
    # the heading of the descriptor frame (direction A -> B in the map minus in the query), as the GPU test reads it,
    # and the smallest Hamming distance over that bank and its two neighbours
    pq = np.arctan2(xq[:, 1, 1] - xq[:, 0, 1], xq[:, 1, 0] - xq[:, 0, 0])
    pm = np.arctan2(xm[:, 1, 1] - xm[:, 0, 1], xm[:, 1, 0] - xm[:, 0, 0])
    bab = np.round((pm - pq) / (2 * np.pi / A.BANKS)).astype(np.int64) % A.BANKS
    mc64 = F['code_m'].astype(np.uint64)
    hb, F['_cb'] = [], []
    for dbk in (-1, 0, 1):
        cb = Q['code_banks'][q, ((bab + dbk) % A.BANKS)[:, None].repeat(3, 1)]
        F['_cb'].append(cb.astype(np.uint64))
        hb.append(A.popcount(np.bitwise_xor(cb.astype(np.uint64), mc64)))
    F['ham_ab'] = hb[1]
    F['ham_ab3'] = np.minimum(np.minimum(hb[0], hb[1]), hb[2])
    return F


# ---- tests: each returns a (n,) bool of candidates kept --------------------------------------------------------
def t_type(F, **_):
    return (F['tq'] == F['tm']).all(1)


def t_band(F, **_):
    both = (F['tq'] == 1) & (F['tm'] == 1) & (F['band_q'] >= 0) & (F['band_m'] >= 0)
    return (~both | (F['band_q'] == F['band_m'])).all(1)


def t_top(F, tol=1.0, **_):
    both = (F['tq'] == 0) & (F['tm'] == 0) & np.isfinite(F['top_q']) & np.isfinite(F['top_m'])
    return (~both | (np.abs(F['top_q'] - F['top_m']) <= tol)).all(1)


def t_top_all(F, tol=1.0, **_):
    both = np.isfinite(F['top_q']) & np.isfinite(F['top_m'])
    return (~both | (np.abs(F['top_q'] - F['top_m']) <= tol)).all(1)


def _arms_both(F):
    return (F['tq'] == 1) & (F['tm'] == 1) & np.isfinite(F['beta_q']) & np.isfinite(F['beta_m'])


def t_beta(F, tol=30.0, **_):
    both = _arms_both(F)
    d = np.abs(wrap(F['beta_m'] - F['beta_q'] - F['th'][:, None]))
    return (~both | (d <= tol * DEG)).all(1)


def t_beta_strict(F, tol=30.0, **_):
    """Corner pairs whose arms are missing on one side fail (a corner without arms is not kept)."""
    corner = (F['tq'] == 1) | (F['tm'] == 1)
    both = _arms_both(F)
    d = np.abs(wrap(F['beta_m'] - F['beta_q'] - F['th'][:, None]))
    return (~corner | (both & (d <= tol * DEG))).all(1)


def t_omega(F, tol=20.0, **_):
    both = _arms_both(F)
    return (~both | (np.abs(F['om_q'] - F['om_m']) <= tol * DEG)).all(1)


def t_convex(F, **_):
    both = _arms_both(F) & (F['cv_q'] >= 0) & (F['cv_m'] >= 0)
    return (~both | (F['cv_q'] == F['cv_m'])).all(1)


def t_axis(F, tol=30.0, elong=1.5, **_):
    both = (F['tq'] == 0) & (F['tm'] == 0) & (F['el_q'] >= elong) & (F['el_m'] >= elong)
    d = np.abs(((F['ax_m'] - F['ax_q'] - F['th'][:, None]) + np.pi / 2) % np.pi - np.pi / 2)
    return (~both | (d <= tol * DEG)).all(1)


def t_code(F, k=6, **_):
    return (~F['code_ok'] | (F['ham'] <= k)).all(1)


def t_code_sum(F, k=18, **_):
    h = np.where(F['code_ok'], F['ham'], 0)
    return h.sum(1) <= k


def t_code_ab(F, k=18, **_):
    h = np.where(F['code_ok'], F['ham_ab'], 0)
    return h.sum(1) <= k


def t_code_ab3(F, k=18, **_):
    h = np.where(F['code_ok'], F['ham_ab3'], 0)
    return h.sum(1) <= k


def t_res(F, rc=0.3, ro=0.5, **_):
    lim = np.where(F['tq'] == 1, rc, ro)
    return (F['res'] <= lim).all(1)


def t_dist(F, r=0.6, **_):
    return F['dist'] <= r


TESTS = {
    'type': (t_type, [{}], 'type of each landmark (object / corner)', '0 (tag exists)'),
    'band': (t_band, [{}], 'corner band (low / high), corner pairs', '1 bit'),
    'top': (t_top, [dict(tol=t) for t in (0.5, 1.0, 1.5)], 'object top above ground, |d| <= tol (m)', '1 byte'),
    'top_all': (t_top_all, [dict(tol=t) for t in (0.5, 1.0, 1.5)], 'top above ground, every landmark', '1 byte'),
    'beta': (t_beta, [dict(tol=t) for t in (15, 20, 30, 45)], 'corner bisector at the candidate heading (deg)',
             '1 byte'),
    'beta_strict': (t_beta_strict, [dict(tol=t) for t in (20, 30, 45)], 'bisector, corners without arms fail',
                    '1 byte'),
    'omega': (t_omega, [dict(tol=t) for t in (10, 20, 30)], 'corner opening angle (deg)', '4 bits'),
    'convex': (t_convex, [{}], 'convex / concave corner', '1 bit'),
    'axis': (t_axis, [dict(tol=t, elong=e) for t in (20, 30) for e in (1.5, 2.0)], 'object axis at the heading (deg)',
             '1 byte'),
    'code': (t_code, [dict(k=k) for k in (3, 4, 5, 6, 8)], 'shape code (32 bits) Hamming <= k per landmark', '4 bytes'),
    'code_sum': (t_code_sum, [dict(k=k) for k in (9, 12, 15, 18)], 'shape code, summed Hamming <= k', '4 bytes'),
    'code_ab': (t_code_ab, [dict(k=k) for k in (12, 15, 18, 21, 24)], 'shape code at the A->B heading (GPU form), summed', '4 bytes'),
    'code_ab3': (t_code_ab3, [dict(k=k) for k in (12, 15, 18, 21, 24)], 'shape code, best of 3 neighbouring banks, summed', '4 bytes'),
    'res': (t_res, [dict(rc=rc, ro=ro) for rc, ro in ((0.3, 0.5), (0.4, 0.5), (0.4, 0.6), (0.5, 0.6), (0.3, 0.4))],
            'fit residual per landmark: corners <= rc, objects <= ro (m)', '0'),
    'dist': (t_dist, [dict(r=r) for r in (0.4, 0.5, 0.6, 0.7)], 'descriptor radius (m) instead of 0.8', '0'),
}


EXTRA = {   # looser settings for the combinations only
    'top_all': [dict(tol=2.0), dict(tol=2.5)],
    'beta': [dict(tol=60)],
    'omega': [dict(tol=45)],
    'code_sum': [dict(k=21), dict(k=24), dict(k=27)],
    'code_ab3': [dict(k=27)],
    'res': [dict(rc=0.45, ro=0.6)],
}


def score(F, keep):
    t, w = F['true'], F['w']
    kt = keep[t].mean() if t.any() else np.nan
    wc = w[~t]
    kc = (wc * keep[~t]).sum() / wc.sum()
    return float(kt), float(1.0 / max(kc, 1e-12))


def cmd_table(a):
    sets = a.sets.split(',')
    Fs = {s: features(s) for s in sets}
    out = {}
    lines = ['| test | params | ' + ' | '.join(f'{s}: true kept / factor' for s in sets) + ' | mean: true kept / factor / bits | cost per map landmark |',
             '|---|---|' + '---|' * len(sets) + '---|---|']
    for name, (fn, plist, desc, cost) in TESTS.items():
        for pr in plist:
            vals = [score(Fs[s], fn(Fs[s], **pr)) for s in sets]
            kt = np.mean([v[0] for v in vals])
            fac = 1.0 / np.mean([1.0 / v[1] for v in vals])
            out[f'{name} {json.dumps(pr)}'] = dict(sets={s: v for s, v in zip(sets, vals)}, kept=kt, factor=fac)
            lines.append(f'| {name} | {json.dumps(pr)} | ' + ' | '.join(f'{100 * v[0]:.1f}% / {v[1]:.2f}' for v in vals)
                         + f' | {100 * kt:.1f}% / {fac:.2f} / {np.log2(fac):.2f} | {cost} |')
    # combinations: beam search over one parameter set per test family, every set keeps >= 90% of its true candidates
    combos = {}
    for n, (fn, plist, _, _) in TESTS.items():
        if n in ('dist', 'beta_strict', 'code'):
            continue
        for pr in plist + EXTRA.get(n, []):
            combos[f'{n} {json.dumps(pr)}'] = (n, pr)
    masks = {s: {k: TESTS[n][0](Fs[s], **pr) for k, (n, pr) in combos.items()} for s in sets}

    beam = [((), {s: np.ones(len(Fs[s]['true']), bool) for s in sets}, None)]
    best_by_size = []
    for size in range(1, 6):
        nxt = {}
        for keys, cur, _ in beam:
            fams = {combos[k][0].split('_')[0] for k in keys}
            for k in combos:
                if combos[k][0].split('_')[0] in fams:
                    continue
                kk = tuple(sorted(keys + (k,)))
                if kk in nxt:
                    continue
                mk = {s: cur[s] & masks[s][k] for s in sets}
                vals = [score(Fs[s], mk[s]) for s in sets]
                kt_rule = np.mean([v[0] for v in vals]) if a.rule == 'mean' else min(v[0] for v in vals)
                if kt_rule < 0.9:
                    continue
                fac = 1.0 / np.mean([1.0 / v[1] for v in vals])
                nxt[kk] = (mk, (fac, vals))
        beam = [(kk, v[0], v[1]) for kk, v in sorted(nxt.items(), key=lambda kv: -kv[1][1][0])[:12]]
        if not beam:
            break
        best_by_size.append((beam[0][0], beam[0][2]))
    hist = [dict(tests=list(kk), factor=v[0], kept=float(np.mean([x[0] for x in v[1]])),
                 sets={s: x for s, x in zip(sets, v[1])}) for kk, v in best_by_size]
    lines.append('')
    lines.append('Best combination per number of tests (beam search; ' + ('the mean over the sets keeps' if a.rule == 'mean'
                 else 'every set keeps') + ' at least 90% of the true candidates):')
    lines.append('')
    lines.append('| tests | combination | ' + ' | '.join(f'{s}: true kept / factor' for s in sets) + ' | mean true kept / factor / bits |')
    lines.append('|---|---|' + '---|' * len(sets) + '---|')
    for h in hist:
        lines.append(f"| {len(h['tests'])} | {'; '.join(h['tests'])} | " + ' | '.join(f'{100 * v[0]:.1f}% / {v[1]:.2f}' for v in h['sets'].values())
                     + f" | {100 * h['kept']:.1f}% / {h['factor']:.2f} / {np.log2(h['factor']):.2f} |")
    # repeatability of the attributes on true pairs (landmark level)
    lines.append('')
    lines.append('Attributes on the true candidates (landmark pairs of true candidates; median):')
    lines.append('')
    for s in sets:
        F = Fs[s]
        t = F['true']
        ab = _arms_both(F)[t]
        cq = (F['tq'][t] == 1)
        dbeta = np.abs(wrap(F['beta_m'] - F['beta_q'] - F['th'][:, None]))[t][ab] / DEG
        dom = np.abs(F['om_q'] - F['om_m'])[t][ab] / DEG
        cv = (F['cv_q'] == F['cv_m'])[t][ab]
        ham = F['ham'][t][F['code_ok'][t]]
        hamc = F['ham'][~t][F['code_ok'][~t]]
        oo = ((F['tq'] == 0) & (F['tm'] == 0) & np.isfinite(F['top_q']) & np.isfinite(F['top_m']))
        dtop = np.abs(F['top_q'] - F['top_m'])[t][oo[t]]
        dtopc = np.abs(F['top_q'] - F['top_m'])[~t][oo[~t]]
        lines.append(f'- {s}: true candidates {int(t.sum())}, chance rows {int((~t).sum())} (weighted '
                     f'{F["w"][~t].sum():.3g}); query corners with arms {np.isfinite(F["beta_q"][t][cq]).mean():.2f}, '
                     f'map corners with arms {np.isfinite(F["beta_m"][t][F["tm"][t] == 1]).mean():.2f}; |d beta| '
                     f'median {np.median(dbeta):.1f} deg (p90 {np.percentile(dbeta, 90):.1f}); |d omega| median '
                     f'{np.median(dom):.1f} deg; convex agree {cv.mean():.2f}; code Hamming true median '
                     f'{np.median(ham):.0f} (p90 {np.percentile(ham, 90):.0f}), chance median {np.median(hamc):.0f}; '
                     f'|d top| objects true median {np.median(dtop):.2f} m, chance {np.median(dtopc):.2f} m; '
                     f'type agree true {(F["tq"] == F["tm"])[t].all(1).mean():.3f}')
    txt = '\n'.join(lines)
    (C.OUT / 'pairs' / f'table_{a.rule}.md').write_text(txt)
    (C.OUT / 'pairs' / f'table_{a.rule}.json').write_text(json.dumps(dict(tests=out, greedy=hist), indent=1))
    print(txt)


def knn_pairs(X, k=16, lo=4.0, hi=20.0):
    """Pairs (i < j) of each point with its k nearest (horizontal) at lo-hi metres (both sides use this rule)."""
    from scipy.spatial import cKDTree
    if len(X) < 2:
        return np.zeros((0, 2), int)
    kk = min(k + 1, len(X))
    d, nn = cKDTree(X[:, :2]).query(X[:, :2], kk, distance_upper_bound=hi)
    i = np.repeat(np.arange(len(X)), kk)
    j, dd = nn.ravel(), d.ravel()
    ok = np.isfinite(dd) & (dd >= lo) & (j < len(X))
    p = np.c_[i[ok], j[ok]]
    p = np.sort(p, axis=1)
    return np.unique(p, axis=0)


# ---- smaller tuples ----------------------------------------------------------------------------------------------
def cmd_small(a):
    from scipy.spatial import cKDTree
    sets = a.sets.split(',')
    rng = np.random.default_rng(3)
    lines = []
    res = {}
    for s in sets:
        Q = dict(np.load(PD / f'{s}_queries.npz'))
        M = dict(np.load(PD / f'{s}_map.npz'))
        offs = np.r_[0, np.cumsum(Q['lens'])]
        mc = np.flatnonzero((M['tag'] == 1) & np.isfinite(M['beta']))
        n_corner = int((M['tag'] == 1).sum())
        mt = cKDTree(M['xyz'][mc])
        # single oriented corner: true pairs and random pairs
        tp, rp = [], []
        for j in range(len(Q['lens'])):
            sl = slice(offs[j], offs[j + 1])
            T = Q['T'][j]
            yaw = np.arctan2(T[1, 0], T[0, 0])
            qi = np.flatnonzero((Q['tag'][sl] == 1) & np.isfinite(Q['beta'][sl])) + offs[j]
            if not len(qi):
                continue
            xw = Q['x'][qi] @ T[:3, :3].T + T[:3, 3]
            d, nn = mt.query(xw, distance_upper_bound=0.5)
            ok = np.isfinite(d)
            tp.append(np.c_[qi[ok], mc[nn[ok]], np.full(ok.sum(), yaw)])
            r = rng.choice(mc, (len(qi), 20))
            rp.append(np.c_[np.repeat(qi, 20), r.ravel(), np.full(r.size, yaw)])
        tp, rp = np.concatenate(tp), np.concatenate(rp)

        def single_tests(P, om, k, conv=True, band=True, use_code=True):
            qi, mi = P[:, 0].astype(int), P[:, 1].astype(int)
            keep = np.abs(Q['omega'][qi] - M['omega'][mi]) <= om * DEG
            if conv:
                keep &= Q['convex'][qi] == M['convex'][mi]
            if band:
                keep &= Q['band'][qi] == M['band'][mi]
            if use_code:
                h = A.popcount(np.bitwise_xor(Q['code_own'][qi].astype(np.uint64), M['code_own'][mi].astype(np.uint64)))
                keep &= h <= k
            return keep
        # heading repeatability of a single corner: bisector against the true heading
        qi, mi = tp[:, 0].astype(int), tp[:, 1].astype(int)
        dbeta = np.abs(wrap(M['beta'][mi] - Q['beta'][qi] - tp[:, 2])) / DEG
        rows = []
        for om, k, cv, bd, uc in ((180, 32, False, False, False), (20, 32, False, False, False), (20, 32, True, True, False),
                                  (20, 8, True, True, True), (20, 6, True, True, True), (20, 4, True, True, True),
                                  (15, 5, True, True, True)):
            kt = single_tests(tp, om, k, cv, bd, uc)
            kr = single_tests(rp, om, k, cv, bd, uc)
            kt_h = kt & (dbeta <= 20)
            rows.append(dict(omega=om, k=k, convex=cv, band=bd, code=uc, true_kept=float(kt.mean()),
                             true_kept_heading20=float(kt_h.mean()), random_pass=float(kr.mean())))
        res[s] = dict(single=rows, corners_map=n_corner, corners_with_arms_map=len(mc),
                      true_pairs=len(tp), query_corners_with_arms=float(np.isfinite(Q['beta'][Q['tag'] == 1]).mean()),
                      map_corners_with_arms=float(len(mc) / max(n_corner, 1)),
                      dbeta_median=float(np.median(dbeta)), dbeta_p90=float(np.percentile(dbeta, 90)),
                      queries=len(Q['lens']), query_corners_per_scan=float(np.median(
                          [((Q['tag'][offs[j]:offs[j + 1]] == 1) & np.isfinite(Q['beta'][offs[j]:offs[j + 1]])).sum()
                           for j in range(len(Q['lens']))])))
        # pair of oriented corners: map pairs within 4-25 m (both directions)
        X = M['xyz'][mc]
        pr = knn_pairs(X)
        pr = np.r_[pr, pr[:, ::-1]]

        def pdesc(xy, z, beta, om):
            v = xy[:, 1] - xy[:, 0]
            phi = np.arctan2(v[:, 1], v[:, 0])
            return np.c_[np.linalg.norm(v, axis=1), z[:, 1] - z[:, 0], wrap(beta[:, 0] - phi), wrap(beta[:, 1] - phi),
                         om[:, 0], om[:, 1]]
        Dm_ = pdesc(X[pr][:, :, :2], X[pr][:, :, 2], M['beta'][mc][pr], M['omega'][mc][pr])
        cls_m = (M['convex'][mc][pr] * 1).astype(int) @ [1, 2] + (M['band'][mc][pr].astype(int) @ [4, 8])
        scale = np.array([0.5, 0.5, 25 * DEG, 25 * DEG, 20 * DEG, 20 * DEG])
        trees = {}
        for c in np.unique(cls_m):
            sel = cls_m == c
            Z = Dm_[sel] / scale
            # wrap-around of the two angles: copies shifted by 2 pi
            ext = [Z]
            for col in (2, 3):
                for sgn in (-1, 1):
                    near = np.abs(Dm_[sel][:, col]) > np.pi - 25 * DEG
                    Zc = Z[near].copy()
                    Zc[:, col] += sgn * 2 * np.pi / scale[col]
                    ext.append(Zc)
            trees[c] = cKDTree(np.concatenate(ext))
        # query pairs: within one scan, both corners with arms
        tkept, tall, ccount, npairs_q = 0, 0, [], []
        for j in range(len(Q['lens'])):
            sl = slice(offs[j], offs[j + 1])
            qi = np.flatnonzero((Q['tag'][sl] == 1) & np.isfinite(Q['beta'][sl])) + offs[j]
            if len(qi) < 2:
                continue
            xq = Q['x'][qi]
            qp = knn_pairs(xq)
            if not len(qp):
                continue
            npairs_q.append(len(qp))
            Dq = pdesc(xq[qp][:, :, :2], xq[qp][:, :, 2], Q['beta'][qi][qp], Q['omega'][qi][qp])
            cls_q = (Q['convex'][qi][qp].astype(int) @ [1, 2]) + (Q['band'][qi][qp].astype(int) @ [4, 8])
            sub = rng.choice(len(qp), min(len(qp), 200), replace=False)
            for u in sub:
                tr = trees.get(cls_q[u])
                ccount.append(0 if tr is None else len(tr.query_ball_point(Dq[u] / scale, 1.0, p=np.inf)))
            # true: both corners have a true partner in the map, and that map pair passes the box
            T = Q['T'][j]
            xw = xq @ T[:3, :3].T + T[:3, 3]
            d, nn = mt.query(xw, distance_upper_bound=0.5)
            ok = np.isfinite(d)
            good = ok[qp[:, 0]] & ok[qp[:, 1]]
            if good.any():
                g = qp[good]
                mpair = np.c_[nn[g[:, 0]], nn[g[:, 1]]]
                Dt = pdesc(X[mpair][:, :, :2], X[mpair][:, :, 2], M['beta'][mc][mpair], M['omega'][mc][mpair])
                Dg = Dq[good]
                dd = np.abs(Dt - Dg)
                dd[:, 2:4] = np.abs(wrap(Dt[:, 2:4] - Dg[:, 2:4]))
                inbox = (dd <= scale).all(1)
                cm_ = (M['convex'][mc][mpair].astype(int) @ [1, 2]) + (M['band'][mc][mpair].astype(int) @ [4, 8])
                inbox &= cm_ == cls_q[good]
                tkept += int(inbox.sum())
                tall += int(len(g))
        res[s]['pair'] = dict(map_pairs=int(len(pr) // 2), cand_per_query_pair_mean=float(np.mean(ccount)),
                              cand_per_query_pair_median=float(np.median(ccount)), true_pairs=tall,
                              true_kept=float(tkept / max(tall, 1)), query_pairs_per_scan=float(np.median(npairs_q)))
        lines.append(f'{s}: {json.dumps(res[s])}')
    (C.OUT / 'pairs' / 'small.json').write_text(json.dumps(res, indent=1))
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('table', 'small'):
        p = sp.add_parser(c)
        p.add_argument('--sets', default='kitti13,nclt,mulran03')
        p.add_argument('--rule', default='min')
    a = ap.parse_args()
    {'table': cmd_table, 'small': cmd_small}[a.cmd](a)


if __name__ == '__main__':
    main()
