"""Round 6, part T (agent "desc", docs/sat_desc.md section 14): feature-based tuple selection, ORACLE count as B1
(``ds_r4_b1.py``) at 30,000 corners per km2. The same rule on the map side and the query side, from the corner's own
data (position, Harris strength, 8-byte code); query codes of the bank of the true heading (what a 12-bank vote
would use in the right bank).
Rules: T0 nearest neighbours (map 8, query 12); T1-R: among the corners within R m the k (map 8, query 12) nearest in
Hamming distance to the anchor's code; T2-30: the k farthest; T3: only the rarest 30% of codes (fewest of 4,096
sampled map codes within Hamming 19), then nearest; T4: only the strongest 30% (Harris strength, per image / map
window), then nearest; T6: T4 then T1-30. T5 (self-test of repeatability) is not done.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r6_t.py --seq AMvalley01
Output: results/ds-r6-t-<seq>.csv (per query and rule).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402
import ds_r4_b1 as B1  # noqa: E402
import ds_size as SZ  # noqa: E402
from ellipse_recog.core.levels import anchor_pairs, anchor_triples  # noqa: E402

RULES = ['T0', 'T1-15', 'T1-30', 'T2-30', 'T3', 'T4', 'T6']
MAPS = {'AMvalley01': ('amtown', 12500.0, 'harris05_d30k_ow4'), 'AMtown02': ('amtown', 12500.0, 'harris05_d30k_ow4'),
        'HKisland01': ('hkisland', 11000.0, 'harris05_d30k_ow4'), 'VPAIR-even': ('vpair', None, 'harris05_d30k_ow4_c2144')}
POP = R3.POP


def ham(a, b):
    return POP[a ^ b].sum(-1)


def code_tuples(x, c, R, k, far, kind):
    """Tuples of the code rule: each anchor with the k corners within R m nearest (far: farthest) in Hamming."""
    n = len(x)
    N = np.full((n, k), n, np.int64)                   # index n: no neighbour
    for a, js in enumerate(cKDTree(x).query_ball_point(x, R)):
        js = np.asarray(js, np.int64)
        js = js[js != a]
        if len(js):
            h = ham(c[js], c[a])
            js = js[np.argsort(-h if far else h, kind='stable')[:k]]
            N[a, :len(js)] = js
    xp = np.r_[x, np.full((1, 2), np.nan)]
    A = np.arange(n)
    with np.errstate(invalid='ignore'):
        if kind == 2:
            d = np.linalg.norm(xp[N] - x[:, None], axis=-1)
            r, cc = np.nonzero((d >= B1.SMIN) & (d <= B1.SMAX))
            T = np.stack([A[r], N[r, cc]], 1)
        else:
            ci, cj = np.triu_indices(k, 1)
            Pi, Pj = xp[N[:, ci]], xp[N[:, cj]]
            sp = np.maximum(np.maximum(np.linalg.norm(Pi - x[:, None], axis=-1), np.linalg.norm(Pj - x[:, None], axis=-1)),
                            np.linalg.norm(Pi - Pj, axis=-1))
            r, cc = np.nonzero((sp >= B1.SMIN) & (sp <= B1.SMAX))
            T = np.stack([A[r], N[r, ci[cc]], N[r, cj[cc]]], 1)
    return np.unique(np.sort(T, 1), axis=0) if len(T) else np.zeros((0, kind), np.int64)


def tuples(rule, x, c, s, rare, take, kind):
    """Tuples (indices into x) of ``rule``; ``s`` strength, ``rare`` mask; kind 2 pairs, 3 triples."""
    near = anchor_pairs if kind == 2 else anchor_triples
    sel = np.arange(len(x))
    if rule in ('T3', 'T4', 'T6'):
        sel = np.flatnonzero(rare) if rule == 'T3' else np.flatnonzero(s >= np.nanquantile(s, 0.7))
    if len(sel) < kind:
        return np.zeros((0, kind), np.int64), sel
    xs, cs = x[sel], c[sel]
    if rule in ('T0', 'T3', 'T4'):
        T = near(xs, take, B1.RAD, B1.SMIN, B1.SMAX)
    elif rule == 'T6':
        T = code_tuples(xs, cs, 30.0, take, False, kind)
    else:
        R = float(rule.split('-')[1])
        T = code_tuples(xs, cs, R, take, rule.startswith('T2'), kind)
    return sel[T], sel


def map_scores(area, det, xs):
    from ellipse_recog.aerial import mapdef as MD
    md = MD.get(area)
    sh = np.asarray(md.shift(), float)[:2]
    X, S = [], []
    for (i, j) in md.chunk_range(xs.min(0) + sh, xs.max(0) + sh):
        f = f'{md.bigmap}/{det}/{i}_{j}.npz'
        if os.path.exists(f):
            z = np.load(f)
            X.append(z['x'] - sh)
            S.append(z['score'])
    X, S = np.concatenate(X), np.concatenate(S)
    d, k = cKDTree(X).query(xs)
    return np.where(d < 0.01, S[k], np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--every', type=int, default=20)
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    area, half, qdet = MAPS[a.seq]
    det, mp = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19'
    seq = DV.make_seq(a.seq)
    mx = np.asarray(PC.box_landmarks(mp, half, area))[:, :2]
    md = np.asarray(PC.box_dirs(mp, half, det, area), np.float64)
    mc = np.load(R3.code_path(mp, half, area))
    tree = cKDTree(mx)
    qcodes = np.load(R3.qcode_path(a.seq, qdet))
    thr = json.load(open(f'{SZ.SIZE}/thr.json'))['bin64']
    t8, t64 = thr['thr8'], thr['thr64']
    rng = np.random.default_rng(6)
    samp = mc[rng.integers(len(mc), size=4096)]
    rarity = lambda c: (POP[c[:, None, :] ^ samp[None]].sum(-1) <= 19).sum(1)  # noqa: E731
    rare_thr = np.quantile(rarity(mc[rng.integers(len(mc), size=20000)]), 0.3)
    rows, t0 = [], time.time()
    for n, f in enumerate(seq.frames):
        R, t, _ = seq.truth(int(f))
        R, t = np.asarray(R)[:2, :2], np.asarray(t)[:2]
        h = DV.heading(R)
        zq = np.load(DV.own_det(a.seq, qdet + 's', f))
        q80, qd = seq.points(int(f), qdet)
        assert np.allclose(zq['q'], q80)
        q, qs = q80 * seq.agl(int(f)) / 80.0, zq['score']
        b = int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12
        qcb = qcodes[f'f{int(f)}']
        qc = qcb[b]
        P = q @ R.T + t
        dd, jj = tree.query(P, distance_upper_bound=2.0)
        rep = np.isfinite(dd)
        rep[rep] = B1.dir_ok(qd[rep], md[jj[rep]], h)
        m_of = np.where(rep, jj, -1)
        c_q = np.full(len(q), -9.0)
        c_q[rep] = B1.cos64(qc[rep], mc[jj[rep]])
        loc = np.flatnonzero(np.all(np.abs(mx - P.mean(0)) <= np.abs(P - P.mean(0)).max(0) + 120.0, 1))
        ms_loc = map_scores(area, det, mx[loc])
        q_rare = rarity(qc) <= rare_thr
        m_rare = rarity(mc[loc]) <= rare_thr
        chance = n % a.every == 0
        if chance:
            ang = rng.uniform(0, 2 * np.pi)
            win = np.flatnonzero(np.all(np.abs(mx - t - 1500.0 * np.array([math.cos(ang), math.sin(ang)])) <= 500.0, 1))
            ms_win, w_rare = map_scores(area, det, mx[win]), rarity(mc[win]) <= rare_thr
        for rule in RULES:
            row = dict(frame=int(f), agl=seq.agl(int(f)), rule=rule)
            for kind, nm in ((3, 't3'), (2, 't2')):
                QT, sel = tuples(rule, q, qc, qs, q_rare, B1.QTAKE, kind)
                if kind == 3:
                    QT = B1.capped(q, QT)
                    row['selected'], row['selected_repeat'] = len(sel), float(rep[sel].mean()) if len(sel) else 0.0
                MT, _ = tuples(rule, mx[loc], mc[loc], ms_loc, m_rare, 8, kind)
                S = B1.keyset(loc[MT])
                ok = np.all(rep[QT], 1) if len(QT) else np.zeros(0, bool)
                cand = QT[ok]
                tr = np.asarray([tuple(sorted(m_of[r].tolist())) in S and len(set(m_of[r].tolist())) == kind
                                 for r in cand], bool)
                cmin = c_q[cand].min(1) if len(cand) else np.zeros(0)
                row[f'{nm}_true8'] = int((tr & (cmin >= t8)).sum()) if len(cand) else 0
                row[f'{nm}_q'] = len(QT)
                if chance:
                    MW, _ = tuples(rule, mx[win], mc[win], ms_win, w_rare, 8, kind)
                    fn = B1.chance_triples if kind == 3 else B1.chance_pairs
                    c = fn(q, qd, qcb, QT, mx, md, mc, win[MW], t8, t64)
                    row[f'{nm}_chance8'] = c[1]
            rows.append(row)
        if n % 50 == 0:
            print(f'  {a.seq} {n}/{len(seq.frames)} {time.time() - t0:.0f} s', flush=True)
    pd.DataFrame(rows).to_csv(f'{D.RES}/ds-r6-t-{a.seq}.csv', index=False)
    print(f'{a.seq}: {len(seq.frames)} queries, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
